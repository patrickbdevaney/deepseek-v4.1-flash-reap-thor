// lf_demote.h — C2-384 runtime demote list (V41_DEMOTE=<json>, ops/c2/c384_demote.py; owner go 2026-12-17).
//
// D resident D2 IQ1_M experts per layer are NOT uploaded at load and are served by lazy-fill like tail experts, their
// records read IN PLACE from the build's layer-LL.safetensors (no rebuild, no copy on disk). Header-only and CUDA-free:
// tests/gate_lf_demote.cpp checks the same code the engine runs.
//
// Layout (verified by c384_demote.py and again here): the last pool of a layer is plain D2_IQ1_M, its w1 / w3 / w2 are
// three stacked U8 [hi - lo, part] tensors (first 0), part = 2,580,480 = the tail record's part, so a demoted expert
// is three reads (w1 | w3 | w2) into one 3 x part slot, exactly the tail record layout in memory. The file offsets are
// not 4 KiB aligned (safetensors header length), so the O_DIRECT reader goes through pread_aligned (bounce buffer).
//
// Engine contract (src/v41_model.cu, src/v41_lazy.cpp):
//   - Store skips the demoted stacked rows of those three tensors (drops()); their pointer-table entries stay null and
//     the slot numbering of the build is unchanged (n_slots, pools, every other slot's pointer).
//   - bind_layer serves a fresh slot_of with the demoted rows set to -1 (the build's own tensor is untouched).
//   - lazy-fill treats a demoted row as a tail row whose source is (layer file, off[3]); its canonical combine key is
//     its ORIGINAL resident slot, so SYNC + demote sums in the same order as SYNC without it (bit-identical output).
//   - the plan's list_sha256 tags the C1 prefix-cache fingerprint (ASYNC output depends on the demote set).
#pragma once
#include "safetensors.h"
#include "third_party/json.hpp"
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <unistd.h>

namespace lfd {

static constexpr size_t PART = 2580480;          // D2 IQ1_M bytes of one expert projection (2048 x 4096 / 4096 x 2048)
static constexpr size_t ALIGN = 4096;

struct Rec { int row = -1, slot = -1, stacked = -1; uint64_t off[3] = {0, 0, 0}; };
struct Layer {
    int L = -1, lo = 0, hi = 0;
    std::string file;                             // absolute path of layer-LL.safetensors
    std::string tensor[3];                        // w1, w3, w2 stacked tensor names
    std::vector<Rec> recs;
};
struct Plan {
    std::string path, list_sha256;
    int D = 0;
    std::map<int, Layer> layers;
    int total() const { int n = 0; for (const auto& kv : layers) n += (int)kv.second.recs.size(); return n; }
    const Layer* layer(int L) const { auto it = layers.find(L); return it == layers.end() ? nullptr : &it->second; }
    std::string tag() const { return "|dm" + list_sha256.substr(0, 12); }
    // stacked tensor name -> sorted stacked indices the Store must not load
    std::unordered_map<std::string, std::vector<int>> drops() const {
        std::unordered_map<std::string, std::vector<int>> d;
        for (const auto& kv : layers)
            for (int j = 0; j < 3; ++j) {
                auto& v = d[kv.second.tensor[j]];
                for (const auto& r : kv.second.recs) v.push_back(r.stacked);
                std::sort(v.begin(), v.end());
            }
        return d;
    }
};

// stacked index -> compact position after dropping `drop` (sorted) from n rows; -1 = dropped
inline std::vector<int> compact_pos(int n, const std::vector<int>& drop) {
    std::vector<int> pos(n, 0);
    for (int i : drop) {
        if (i < 0 || i >= n) throw std::runtime_error("demote: stacked index " + std::to_string(i) + " out of range " + std::to_string(n));
        pos[i] = -1;
    }
    int c = 0;
    for (int i = 0; i < n; ++i) if (pos[i] == 0) pos[i] = c++;
    return pos;
}

// the slot_of a demote-aware engine serves: demoted rows -1, everything else the build's slot
inline std::vector<int> demoted_slot_of(const std::vector<int>& slot_of, const Layer& ly) {
    std::vector<int> s = slot_of;
    for (const auto& r : ly.recs) {
        if (r.row < 0 || r.row >= (int)s.size() || s[r.row] != r.slot)
            throw std::runtime_error("demote: L" + std::to_string(ly.L) + " row " + std::to_string(r.row) + " is not resident in slot " + std::to_string(r.slot));
        s[r.row] = -1;
    }
    return s;
}

// O_DIRECT read of [off, off + len) into dst when off / len / dst may be unaligned: the 4 KiB-aligned window is read
// into `bounce` (posix_memalign'd, grown as needed) and the wanted bytes copied out. A short read is accepted only
// past the wanted end (a tensor ending at an unaligned EOF). Returns false on an I/O error or a short read.
inline bool pread_aligned(int fd, uint8_t* dst, size_t len, off_t off, uint8_t*& bounce, size_t& cap) {
    const off_t a0 = off & ~(off_t)(ALIGN - 1);
    const size_t head = (size_t)(off - a0), need = head + len, span = (need + ALIGN - 1) & ~(ALIGN - 1);
    if (span > cap) {
        free(bounce); bounce = nullptr; cap = 0;
        if (posix_memalign((void**)&bounce, ALIGN, span)) return false;
        cap = span;
    }
    size_t got = 0;
    while (got < need) {
        const ssize_t r = pread(fd, bounce + got, span - got, a0 + (off_t)got);
        if (r < 0) { if (errno == EINTR) continue; return false; }
        if (r == 0) break;
        got += (size_t)r;
        if (got % ALIGN) break;                   // EOF inside this block
    }
    if (got < need) return false;
    memcpy(dst, bounce + head, len);
    return true;
}

// Load + validate a demote list against the build: format, keep-set, the last pool's spec (thor.json "pools"), the
// layer file's safetensors header (dtype/shape/offsets recomputed here and compared with the list's), and slot_of.
inline Plan load(const std::string& path, const std::string& build_dir, const std::string& thor_json_text) {
    std::string txt;
    {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("V41_DEMOTE: cannot open " + path);
        char buf[1 << 16]; size_t n;
        while ((n = fread(buf, 1, sizeof buf, f)) > 0) txt.append(buf, n);
        fclose(f);
    }
    const auto j = nlohmann::json::parse(txt);
    if (j.value("format", "") != "v41-demote-1") throw std::runtime_error("V41_DEMOTE: " + path + ": format is not v41-demote-1");
    if (thor_json_text.empty()) throw std::runtime_error("V41_DEMOTE needs a thor-v1 build (thor.json)");
    const auto t = nlohmann::json::parse(thor_json_text);
    if (j.value("keepset_sha256", "") != t.value("keepset_sha256", "x"))
        throw std::runtime_error("V41_DEMOTE: list keepset " + j.value("keepset_sha256", "") + " != build " + t.value("keepset_sha256", ""));
    if (!t.contains("pools")) throw std::runtime_error("V41_DEMOTE: the build has no D2 pools");
    if (j.value("part", (size_t)0) != PART) throw std::runtime_error("V41_DEMOTE: part bytes != D2 IQ1_M 2580480");
    Plan P; P.path = path; P.list_sha256 = j.value("list_sha256", ""); P.D = j.value("D", 0);
    if (P.list_sha256.size() < 12) throw std::runtime_error("V41_DEMOTE: list_sha256 missing");
    for (auto it = j["layers"].begin(); it != j["layers"].end(); ++it) {
        Layer ly; ly.L = std::stoi(it.key());
        const auto& e = it.value();
        const std::string Ls = std::to_string(ly.L), p = "V41_DEMOTE L" + Ls + ": ";
        if (!t["pools"].contains(Ls)) throw std::runtime_error(p + "the build has no pools for this layer");
        const auto& spec = t["pools"][Ls];
        const auto& last = spec["pools"].back();
        if (last.value("q13", "") != "D2_IQ1_M" || last.value("q2", "") != "D2_IQ1_M" || last.value("split13", 0) || last.value("split2", 0))
            throw std::runtime_error(p + "the last pool is not plain D2_IQ1_M");
        ly.lo = last["lo"].get<int>(); ly.hi = last["hi"].get<int>();
        if (ly.hi != spec["n_slots"].get<int>() || e.value("pool_lo", -1) != ly.lo || e.value("pool_hi", -1) != ly.hi)
            throw std::runtime_error(p + "pool range mismatch");
        ly.file = build_dir + "/" + e["file"].get<std::string>();
        const char* nm[3] = {"w1", "w3", "w2"};
        st::SafeTensors sh(ly.file);                         // header only (mmap; the data pages are never touched)
        uint64_t base[3];
        for (int q = 0; q < 3; ++q) {
            const auto& src = last["src"][nm[q]];
            ly.tensor[q] = src["t"].get<std::string>();
            if (src.value("first", 0) != 0 || e["tensors"][q].get<std::string>() != ly.tensor[q])
                throw std::runtime_error(p + nm[q] + " tensor / first mismatch");
            const auto& T = sh.get(ly.tensor[q]);
            if (T.dtype != "U8" || T.shape.size() != 2 || T.shape[0] != ly.hi - ly.lo || (size_t)T.shape[1] != PART)
                throw std::runtime_error(p + ly.tensor[q] + " is not U8 [" + std::to_string(ly.hi - ly.lo) + ", 2580480]");
            base[q] = sh.dataFileOffset() + (uint64_t)(T.data - sh.dataStart());
        }
        const auto& so = sh.get("layers." + Ls + ".ffn.gate.slot_of");
        if (so.dtype != "I32") throw std::runtime_error(p + "slot_of is not I32");
        std::vector<int> slot_of(so.nbytes / 4);
        memcpy(slot_of.data(), so.data, so.nbytes);
        std::set<int> seen;
        for (const auto& r : e["records"]) {
            Rec R; R.row = r["row"].get<int>(); R.slot = r["slot"].get<int>(); R.stacked = r["stacked"].get<int>();
            if (R.row < 0 || R.row >= (int)slot_of.size() || slot_of[R.row] != R.slot || R.slot < ly.lo || R.slot >= ly.hi ||
                R.stacked != R.slot - ly.lo || !seen.insert(R.row).second)
                throw std::runtime_error(p + "row " + std::to_string(R.row) + ": not a resident of the D2 IQ1_M pool at the listed slot");
            for (int q = 0; q < 3; ++q) {
                R.off[q] = base[q] + (uint64_t)R.stacked * PART;
                if (r["off"][q].get<uint64_t>() != R.off[q])
                    throw std::runtime_error(p + "row " + std::to_string(R.row) + ": listed offset != the safetensors header's");
            }
            ly.recs.push_back(R);
        }
        if (!ly.recs.empty()) P.layers[ly.L] = std::move(ly);
    }
    if (P.layers.empty()) throw std::runtime_error("V41_DEMOTE: " + path + " lists no experts");
    return P;
}

} // namespace lfd
