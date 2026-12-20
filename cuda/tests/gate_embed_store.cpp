// gate_embed_store.cpp — CPU unit test for the DS-2 RECLAIM-L (a) embed row store (src/embed_store.cpp), no CUDA.
//   g++ -O2 -std=c++17 -Wall -I include tests/gate_embed_store.cpp src/embed_store.cpp -o build/gate_embed_store
//   build/gate_embed_store DIR      (DIR on the NVMe, so O_DIRECT + io_uring are the paths under test)
// A synthetic "safetensors" file: a header blob of H bytes (H = 768, the KU312 globals offset, and two other odd
// offsets), then rows x dim bf16 with a value pattern unique per (row, column). For every arm (io_uring / pread
// fallback, LRU 0 / 64 / 4096 rows) the store's gather() must equal a plain buffered read of the same rows, over:
// random batches with duplicates, batches > the 256-deep queue, the first and last rows, single-row decode steps
// (the L2 / decode pattern: prompt prefill, then one row per step, then a re-prefill of prompt + output).
// RECLAIM-L L2 (1 GROSS decode-vs-prefill flip at position 84, gap 0.64) is attributed here only if this fails.
#include "embed_store.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; if (fails < 30) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } } while (0)

static uint16_t val(int r, int c) { return (uint16_t)((r * 2654435761u + c * 40503u) >> 7); }

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: gate_embed_store DIR\n"); return 2; }
    const int rows = 3000, dim = 5120;
    std::mt19937 g(1214);
    long gathered = 0;
    for (uint64_t H : {768ull, 4096ull, 12345ull}) {
        const std::string path = std::string(argv[1]) + "/embed_store_test_" + std::to_string(H) + ".bin";
        {
            FILE* f = fopen(path.c_str(), "wb");
            if (!f) { perror(path.c_str()); return 2; }
            std::vector<uint8_t> hdr(H, 0xAB); fwrite(hdr.data(), 1, H, f);
            std::vector<uint16_t> row(dim);
            for (int r = 0; r < rows; ++r) { for (int c = 0; c < dim; ++c) row[c] = val(r, c); fwrite(row.data(), 2, dim, f); }
            const std::vector<uint8_t> pad(777, 0xCD); fwrite(pad.data(), 1, pad.size(), f);   // file end not page aligned
            fclose(f);
        }
        for (int lru : {0, 64, 4096}) {
            EmbedRowStore S;
            std::string err;
            CHECK(S.open(path, H, rows, dim, lru, &err), "open: %s", err.c_str());
            std::vector<uint16_t> out;
            auto check = [&](const std::vector<int>& ids, const char* what) {
                out.assign(ids.size() * dim, 0);
                std::string e2;
                const bool ok = S.gather(ids.data(), (int)ids.size(), out.data(), &e2);
                CHECK(ok, "%s: gather failed: %s", what, e2.c_str());
                long bad = 0;
                for (size_t i = 0; i < ids.size(); ++i)
                    for (int c = 0; c < dim; ++c) bad += out[i * dim + c] != val(ids[i], c);
                CHECK(bad == 0, "H %llu lru %d %s: %ld wrong values over %zu rows", (unsigned long long)H, lru, what, bad, ids.size());
                gathered += (long)ids.size();
            };
            check({0, rows - 1, 0, rows - 1, 1, rows - 2}, "ends + duplicates");
            for (int it = 0; it < 30; ++it) {                         // random batches, duplicates, > queue depth
                const int n = 1 + (int)(g() % 700);
                std::vector<int> ids(n);
                for (auto& x : ids) x = (g() % 4) ? (int)(g() % 50) : (int)(g() % rows);
                check(ids, "random batch");
            }
            // the L2 pattern: prompt prefill, one row per decode step, then re-prefill prompt + output[:k]
            std::vector<int> prompt(16), outp;
            for (auto& x : prompt) x = (int)(g() % rows);
            check(prompt, "prompt");
            for (int t = 0; t < 120; ++t) { const int x = (int)(g() % 200); outp.push_back(x); check({x}, "decode step"); }
            for (int k : {0, 33, 84, 119}) {
                std::vector<int> pre(prompt); pre.insert(pre.end(), outp.begin(), outp.begin() + k);
                check(pre, "re-prefill");
            }
            CHECK(!S.gather(std::vector<int>{rows}.data(), 1, out.data(), &err), "an id past the table must fail");
        }
        unlink(path.c_str());
    }
    printf("embed store: %ld rows gathered over 3 offsets x 3 LRU sizes: %s (%d failures)\n", gathered, fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
