// gate_lf_demote.cpp — CPU test of a V41_DEMOTE list against the real build (read-only; no CUDA).
//   g++ -O2 -std=c++17 -Wall -I include tests/gate_lf_demote.cpp -o build/gate_lf_demote
//   build/gate_lf_demote <demote.json> <build dir (KU312)> <tail dir (tail384)>
// D1 lfd::load (the engine's loader) accepts the list: keep-set, last pool D2_IQ1_M, tensor dtype/shape, slot_of, and
//    the listed offsets == the offsets it recomputes from st::SafeTensors.
// D2 the offsets once more from a raw parse of the safetensors header (u64 length + JSON data_offsets, nlohmann), so
//    neither the list writer (python) nor the engine's header reader is trusted alone.
// D3 served set: tail-file ids (L<LL>.v41tail header) + demoted rows == the non-resident rows of the served slot_of;
//    residents = n_slots - D; Store drops: D unique stacked rows per w1 / w3 / w2 tensor.
// D4 bytes: every demoted part read the engine's way (O_DIRECT, 1 MiB pieces through lfd::pread_aligned into a
//    4 KiB-aligned slot) == a plain buffered pread of the same range.
// D5 refusals: a copy of the list with one offset +4096, one slot moved, or a foreign keep-set must not load.
#include "lf_demote.h"
#include <cstdio>
#include <fcntl.h>
#include <set>
#include <unistd.h>

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; if (fails < 30) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } } while (0)

int main(int argc, char** argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s <demote.json> <build dir> <tail dir>\n", argv[0]); return 2; }
    const std::string list = argv[1], build = argv[2], tail = argv[3];
    lfd::Plan P;
    try { P = lfd::load(list, build, st::read_file(build + "/thor.json")); }
    catch (const std::exception& e) { fprintf(stderr, "FAIL D1: %s\n", e.what()); printf("FAIL (load)\n"); return 1; }
    printf("D1 load: %d records over %zu layers, D %d, list %s\n", P.total(), P.layers.size(), P.D, P.list_sha256.substr(0, 12).c_str());
    const auto drops = P.drops();
    long bytes = 0, pieces = 0;
    uint8_t *slot = nullptr, *ref = nullptr, *bounce = nullptr; size_t cap = 0;
    CHECK(!posix_memalign((void**)&slot, 4096, 3 * lfd::PART) && !posix_memalign((void**)&ref, 4096, lfd::PART), "alloc");
    for (const auto& kv : P.layers) {
        const lfd::Layer& ly = kv.second; const int L = ly.L;
        // D2: raw header parse
        FILE* f = fopen(ly.file.c_str(), "rb");
        uint64_t hl = 0; CHECK(f && fread(&hl, 8, 1, f) == 1, "L%d header length", L);
        std::string hj(hl, '\0'); CHECK(fread(&hj[0], 1, hl, f) == hl, "L%d header", L); fclose(f);
        const auto H = nlohmann::json::parse(hj);
        uint64_t base[3];
        for (int q = 0; q < 3; ++q) {
            const auto& T = H.at(ly.tensor[q]);
            base[q] = 8 + hl + T["data_offsets"][0].get<uint64_t>();
            CHECK(T["data_offsets"][1].get<uint64_t>() - T["data_offsets"][0].get<uint64_t>() == (uint64_t)(ly.hi - ly.lo) * lfd::PART, "L%d tensor bytes", L);
            const auto it = drops.find(ly.tensor[q]);
            CHECK(it != drops.end() && it->second.size() == ly.recs.size() && std::set<int>(it->second.begin(), it->second.end()).size() == ly.recs.size(),
                  "L%d drops of %s", L, ly.tensor[q].c_str());
        }
        for (const auto& r : ly.recs)
            for (int q = 0; q < 3; ++q) CHECK(r.off[q] == base[q] + (uint64_t)r.stacked * lfd::PART, "L%d row %d part %d offset", L, r.row, q);
        // D3: served set vs the tail file + served slot_of
        const auto& so = H.at("layers." + std::to_string(L) + ".ffn.gate.slot_of");
        const uint64_t a = so["data_offsets"][0].get<uint64_t>(), b = so["data_offsets"][1].get<uint64_t>();
        std::vector<int> slot_of((b - a) / 4);
        int fdb = open(ly.file.c_str(), O_RDONLY);
        CHECK(pread(fdb, slot_of.data(), b - a, (off_t)(8 + hl + a)) == (ssize_t)(b - a), "L%d slot_of read", L);
        const std::vector<int> s2 = lfd::demoted_slot_of(slot_of, ly);
        char tn[64]; snprintf(tn, sizeof tn, "/L%02d.v41tail", L);
        std::vector<uint8_t> th(4096);
        int ft = open((tail + tn).c_str(), O_RDONLY);
        CHECK(ft >= 0 && pread(ft, th.data(), 4096, 0) == 4096, "L%d tail header", L);
        if (ft >= 0) close(ft);
        uint32_t hv[4]; memcpy(hv, th.data() + 8, 16);
        std::vector<uint8_t> served(slot_of.size(), 0);
        for (uint32_t i = 0; i < hv[2]; ++i) { int id; memcpy(&id, th.data() + 112 + 4 * i, 4); if (id >= 0 && id < (int)served.size()) served[id] = 1; }
        for (const auto& r : ly.recs) { CHECK(!served[r.row], "L%d demoted row %d is a tail-file row", L, r.row); served[r.row] = 1; }
        int nres = 0;
        for (size_t r = 0; r < slot_of.size(); ++r) { nres += s2[r] >= 0; CHECK((s2[r] < 0) == (bool)served[r], "L%d row %zu served/resident mismatch", L, r); }
        CHECK(nres == ly.hi - (int)ly.recs.size(), "L%d residents %d != n_slots %d - D %zu", L, nres, ly.hi, ly.recs.size());
        // D4: bytes, the engine's read path vs buffered
        int fdd = open(ly.file.c_str(), O_RDONLY | O_DIRECT);
        CHECK(fdd >= 0, "L%d O_DIRECT open", L);
        for (const auto& r : ly.recs) {
            for (int q = 0; q < 3; ++q)
                for (size_t x = 0; x < lfd::PART; x += 1 << 20) {
                    const size_t n = std::min((size_t)1 << 20, lfd::PART - x);
                    CHECK(((uintptr_t)(slot + q * lfd::PART + x) & 4095) == 0, "slot piece alignment");
                    CHECK(lfd::pread_aligned(fdd, slot + q * lfd::PART + x, n, (off_t)(r.off[q] + x), bounce, cap), "L%d row %d O_DIRECT read", L, r.row);
                    ++pieces;
                }
            for (int q = 0; q < 3; ++q) {
                CHECK(pread(fdb, ref, lfd::PART, (off_t)r.off[q]) == (ssize_t)lfd::PART, "L%d buffered read", L);
                CHECK(!memcmp(ref, slot + q * lfd::PART, lfd::PART), "L%d row %d part %d bytes differ", L, r.row, q);
                bytes += lfd::PART;
            }
        }
        posix_fadvise(fdb, 0, 0, POSIX_FADV_DONTNEED);
        close(fdd); close(fdb);
    }
    // D5: tampered copies (temp files) must be refused by the loader
    {
        const auto J = nlohmann::json::parse(st::read_file(list));
        const std::string L0 = J["layers"].begin().key();
        int refused = 0, tried = 0;
        for (int mode = 0; mode < 3; ++mode) {
            auto T = J;
            if (mode == 0) T["layers"][L0]["records"][0]["off"][1] = T["layers"][L0]["records"][0]["off"][1].get<uint64_t>() + 4096;
            if (mode == 1) T["layers"][L0]["records"][0]["slot"] = T["layers"][L0]["records"][0]["slot"].get<int>() + 1;
            if (mode == 2) T["keepset_sha256"] = std::string(64, '0');
            char tmpl[] = "/tmp/gate_lf_demote_json_XXXXXX";
            const int fd = mkstemp(tmpl);
            const std::string txt = T.dump();
            CHECK(fd >= 0 && write(fd, txt.data(), txt.size()) == (ssize_t)txt.size(), "temp list");
            if (fd >= 0) close(fd);
            ++tried;
            try { lfd::load(tmpl, build, st::read_file(build + "/thor.json")); } catch (const std::exception&) { ++refused; }
            unlink(tmpl);
        }
        CHECK(refused == tried, "tampered lists loaded: %d of %d refused", refused, tried);
        printf("D5 refusals: %d of %d tampered lists refused\n", refused, tried);
    }
    printf("D2 offsets == raw header; D3 served set == non-resident rows on %zu layers; D4 %.2f GB in %ld O_DIRECT pieces == buffered\n",
           P.layers.size(), bytes / 1e9, pieces);
    free(slot); free(ref); free(bounce);
    printf("%s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
