// embed_store.h — DS-2 RECLAIM-L (a): embed.weight served from the safetensors file instead of the device arena
// (V41_EMBED_NVME=1; default OFF, and OFF never constructs one of these).
//
// A token row is DIM bf16 = 10,240 B at an arbitrary file offset (KU312 globals.safetensors puts the tensor at byte
// 768), so a row straddles 4 KiB pages: each miss is ONE O_DIRECT read of the 4 KiB-aligned window around it
// (<= 16 KiB), issued through io_uring with raw syscalls (the engram_store.cpp pattern; no liburing on this box).
// O_DIRECT keeps the rows out of the page cache, which on Thor is the same unified pool the weights live in --
// a buffered reader would quietly give back the 1.23 GiB this exists to free.
//
// Recent rows sit in a host LRU (V41_EMBED_LRU rows, default 4096 = 40 MiB): decode reads one row a step and chat
// text reuses a small vocabulary, so most steps never touch the disk. gather() writes rows in caller order into a
// host buffer (the caller's pinned staging buffer); the caller copies that to the device staging table. Host only:
// no CUDA calls in here, so the gather can never touch a captured graph or a stream.
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

class EmbedRowStore {
public:
    ~EmbedRowStore();
    // path: the safetensors file; data_off: absolute byte offset of row 0; rows x dim bf16. lru_rows: host cache rows.
    bool open(const std::string& path, uint64_t data_off, int rows, int dim, int lru_rows, std::string* err);
    // dst[i * dim .. (i+1) * dim) = row ids[i], for i < n. Duplicates are read once. Returns false on an I/O error
    // or an id outside [0, rows).
    bool gather(const int* ids, int n, uint16_t* dst, std::string* err);
    int rows() const { return rows_; }
    int dim() const { return dim_; }
    size_t row_bytes() const { return row_bytes_; }
    size_t lru_bytes() const { return lru_.size(); }
    uint64_t hits() const { return hits_; }
    uint64_t reads() const { return reads_; }
private:
    bool setup_ring(unsigned entries, std::string* err);
    bool read_batch(const std::vector<int>& ids, std::string* err);   // ids.size() <= qd_: rows -> scratch slots
    int lru_get(int id);                       // slot or -1; a hit moves to the front
    int lru_put(int id, const uint8_t* row);   // insert (evicting the tail); returns the slot
    static constexpr size_t ALIGN = 4096, SLOT = 16384;   // aligned read window: 10,240 B + up to 4,095 B lead -> 4 pages
    int fd_ = -1;
    bool direct_ = true;
    uint64_t data_off_ = 0, file_size_ = 0;
    int rows_ = 0, dim_ = 0;
    size_t row_bytes_ = 0;
    // LRU: cap_ slots of row_bytes_, a doubly linked list over slots (head_ = most recent), id <-> slot maps
    int cap_ = 0, used_ = 0, head_ = -1, tail_ = -1;
    std::vector<uint8_t> lru_;
    std::vector<int> prev_, next_, slot_id_;
    std::unordered_map<int, int> slot_of_;
    // aligned read scratch: qd_ slots of SLOT bytes
    uint8_t* scratch_ = nullptr;
    unsigned qd_ = 0;
    std::vector<uint32_t> lead_;               // per scratch slot: row offset inside the aligned window
    // io_uring (raw syscalls)
    int ring_fd_ = -1;
    void* sq_ptr_ = nullptr; size_t sq_sz_ = 0;
    void* cq_ptr_ = nullptr; size_t cq_sz_ = 0;
    void* sqes_ = nullptr; size_t sqes_sz_ = 0;
    unsigned *sq_head_ = nullptr, *sq_tail_ = nullptr, *sq_mask_ = nullptr, *sq_array_ = nullptr;
    unsigned *cq_head_ = nullptr, *cq_tail_ = nullptr, *cq_mask_ = nullptr;
    void* cqes_ = nullptr;
    unsigned sq_entries_ = 0;
    uint64_t hits_ = 0, reads_ = 0;
};
