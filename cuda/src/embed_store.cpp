// embed_store.cpp — see include/embed_store.h. io_uring with raw syscalls, as src/engram_store.cpp (no liburing here).
#include "embed_store.h"
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static int es_setup(unsigned e, io_uring_params* p) { return (int)syscall(__NR_io_uring_setup, e, p); }
static int es_enter(int fd, unsigned sub, unsigned minc, unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, fd, sub, minc, flags, nullptr, 0);
}

bool EmbedRowStore::setup_ring(unsigned entries, std::string* err) {
    io_uring_params p; memset(&p, 0, sizeof p);
    ring_fd_ = es_setup(entries, &p);
    if (ring_fd_ < 0) { *err = std::string("io_uring_setup: ") + strerror(errno); return false; }
    sq_sz_ = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    cq_sz_ = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
    const bool single = p.features & IORING_FEAT_SINGLE_MMAP;
    if (single) { if (cq_sz_ > sq_sz_) sq_sz_ = cq_sz_; cq_sz_ = sq_sz_; }
    sq_ptr_ = mmap(nullptr, sq_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQ_RING);
    if (sq_ptr_ == MAP_FAILED) { sq_ptr_ = nullptr; *err = "mmap sq ring"; return false; }
    cq_ptr_ = single ? sq_ptr_ : mmap(nullptr, cq_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_CQ_RING);
    if (cq_ptr_ == MAP_FAILED) { cq_ptr_ = nullptr; *err = "mmap cq ring"; return false; }
    sqes_sz_ = p.sq_entries * sizeof(io_uring_sqe);
    sqes_ = mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQES);
    if (sqes_ == MAP_FAILED) { sqes_ = nullptr; *err = "mmap sqes"; return false; }
    char* sq = (char*)sq_ptr_; char* cq = (char*)cq_ptr_;
    sq_head_ = (unsigned*)(sq + p.sq_off.head); sq_tail_ = (unsigned*)(sq + p.sq_off.tail);
    sq_mask_ = (unsigned*)(sq + p.sq_off.ring_mask); sq_array_ = (unsigned*)(sq + p.sq_off.array);
    cq_head_ = (unsigned*)(cq + p.cq_off.head); cq_tail_ = (unsigned*)(cq + p.cq_off.tail);
    cq_mask_ = (unsigned*)(cq + p.cq_off.ring_mask); cqes_ = cq + p.cq_off.cqes;
    sq_entries_ = p.sq_entries;
    return true;
}

bool EmbedRowStore::open(const std::string& path, uint64_t data_off, int rows, int dim, int lru_rows, std::string* err) {
    data_off_ = data_off; rows_ = rows; dim_ = dim; row_bytes_ = (size_t)dim * 2;
    if (rows <= 0 || dim <= 0 || row_bytes_ + ALIGN - 1 > SLOT) { *err = "embed row store: row does not fit a read window"; return false; }
    fd_ = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd_ < 0 && errno == EINVAL) { fd_ = ::open(path.c_str(), O_RDONLY); direct_ = false; }   // fs without O_DIRECT
    if (fd_ < 0) { *err = "open " + path + ": " + strerror(errno); return false; }
    struct stat sb; fstat(fd_, &sb); file_size_ = (uint64_t)sb.st_size;
    if (data_off_ + (uint64_t)rows_ * row_bytes_ > file_size_) { *err = path + ": embed rows run past the end of the file"; return false; }
    qd_ = 256;
    if (posix_memalign((void**)&scratch_, ALIGN, (size_t)qd_ * SLOT)) { scratch_ = nullptr; *err = "embed scratch alloc"; return false; }
    lead_.assign(qd_, 0);
    cap_ = std::max(0, lru_rows);
    if (cap_) {
        lru_.assign((size_t)cap_ * row_bytes_, 0);
        prev_.assign(cap_, -1); next_.assign(cap_, -1); slot_id_.assign(cap_, -1);
        slot_of_.reserve((size_t)cap_ * 2);
    }
    std::string rerr;
    if (!setup_ring(qd_, &rerr)) {                     // no io_uring: pread one row at a time (same bytes)
        if (ring_fd_ >= 0) { close(ring_fd_); ring_fd_ = -1; }
        fprintf(stderr, "[embed] io_uring unavailable (%s): pread fallback\n", rerr.c_str());
    }
    return true;
}

EmbedRowStore::~EmbedRowStore() {
    if (sqes_) munmap(sqes_, sqes_sz_);
    if (cq_ptr_ && cq_ptr_ != sq_ptr_) munmap(cq_ptr_, cq_sz_);
    if (sq_ptr_) munmap(sq_ptr_, sq_sz_);
    if (ring_fd_ >= 0) close(ring_fd_);
    if (fd_ >= 0) close(fd_);
    free(scratch_);
}

int EmbedRowStore::lru_get(int id) {
    if (!cap_) return -1;
    auto it = slot_of_.find(id);
    if (it == slot_of_.end()) return -1;
    const int s = it->second;
    if (s != head_) {                                  // unlink, push front
        if (prev_[s] >= 0) next_[prev_[s]] = next_[s];
        if (next_[s] >= 0) prev_[next_[s]] = prev_[s];
        if (tail_ == s) tail_ = prev_[s];
        prev_[s] = -1; next_[s] = head_;
        if (head_ >= 0) prev_[head_] = s;
        head_ = s;
    }
    return s;
}

int EmbedRowStore::lru_put(int id, const uint8_t* row) {
    if (!cap_) return -1;
    int s;
    if (used_ < cap_) s = used_++;
    else {                                             // evict the tail
        s = tail_;
        slot_of_.erase(slot_id_[s]);
        tail_ = prev_[s];
        if (tail_ >= 0) next_[tail_] = -1; else head_ = -1;
    }
    memcpy(lru_.data() + (size_t)s * row_bytes_, row, row_bytes_);
    slot_id_[s] = id; slot_of_[id] = s;
    prev_[s] = -1; next_[s] = head_;
    if (head_ >= 0) prev_[head_] = s;
    head_ = s;
    if (tail_ < 0) tail_ = s;
    return s;
}

// rows ids[j] -> scratch_ + j * SLOT + lead_[j], j < ids.size() <= qd_
bool EmbedRowStore::read_batch(const std::vector<int>& ids, std::string* err) {
    const unsigned k = (unsigned)ids.size();
    auto window = [&](unsigned j, uint64_t& a, uint32_t& len) {
        const uint64_t off = data_off_ + (uint64_t)ids[j] * row_bytes_;
        a = off & ~(uint64_t)(ALIGN - 1);
        lead_[j] = (uint32_t)(off - a);
        len = (uint32_t)((lead_[j] + row_bytes_ + ALIGN - 1) & ~(ALIGN - 1));
    };
    reads_ += k;
    if (ring_fd_ < 0) {
        for (unsigned j = 0; j < k; ++j) {
            uint64_t a; uint32_t len; window(j, a, len);
            ssize_t r;
            do r = pread(fd_, scratch_ + (size_t)j * SLOT, len, (off_t)a); while (r < 0 && errno == EINTR);
            if (r < 0) { *err = std::string("embed row read: ") + strerror(errno); return false; }
            if ((size_t)r < lead_[j] + row_bytes_) { *err = "embed row read: short read"; return false; }
            if (!direct_) posix_fadvise(fd_, (off_t)a, (off_t)len, POSIX_FADV_DONTNEED);
        }
        return true;
    }
    unsigned tail = *sq_tail_;
    for (unsigned j = 0; j < k; ++j) {
        uint64_t a; uint32_t len; window(j, a, len);
        const unsigned idx = tail & *sq_mask_;
        io_uring_sqe* sqe = (io_uring_sqe*)sqes_ + idx;
        memset(sqe, 0, sizeof *sqe);
        sqe->opcode = IORING_OP_READ;
        sqe->fd = fd_;
        sqe->off = a;
        sqe->addr = (uint64_t)(uintptr_t)(scratch_ + (size_t)j * SLOT);
        sqe->len = len;
        sqe->user_data = j;
        sq_array_[idx] = idx;
        ++tail;
    }
    __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);
    unsigned submitted = 0, done = 0;
    bool bad = false;
    while (submitted < k) {                            // the kernel may take fewer than asked
        const int r = es_enter(ring_fd_, k - submitted, 0, 0);
        if (r < 0) { if (errno == EINTR || errno == EAGAIN) continue; *err = std::string("io_uring_enter: ") + strerror(errno); return false; }
        submitted += (unsigned)r;
    }
    while (done < k) {
        unsigned head = *cq_head_;
        const unsigned ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
        if (head == ctail) {
            const int r = es_enter(ring_fd_, 0, 1, IORING_ENTER_GETEVENTS);
            if (r < 0 && errno != EINTR) { *err = std::string("io_uring wait: ") + strerror(errno); return false; }
            continue;
        }
        while (head != ctail) {
            const io_uring_cqe* cqe = (const io_uring_cqe*)cqes_ + (head & *cq_mask_);
            const unsigned j = (unsigned)cqe->user_data;
            if (cqe->res < 0) { bad = true; *err = std::string("embed row read: ") + strerror(-cqe->res); }
            else if (j >= k || (size_t)cqe->res < lead_[j] + row_bytes_) { bad = true; *err = "embed row read: short read"; }
            ++head; ++done;
        }
        __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
    }
    if (!bad && !direct_) {
        for (unsigned j = 0; j < k; ++j) {
            uint64_t a; uint32_t len; window(j, a, len);
            posix_fadvise(fd_, (off_t)a, (off_t)len, POSIX_FADV_DONTNEED);
        }
    }
    return !bad;
}

bool EmbedRowStore::gather(const int* ids, int n, uint16_t* dst, std::string* err) {
    uint8_t* out = reinterpret_cast<uint8_t*>(dst);
    // hits now; each distinct miss once, with every position that wants it
    std::vector<int> miss;
    std::vector<std::vector<int>> where;
    std::unordered_map<int, int> mi;
    for (int i = 0; i < n; ++i) {
        const int id = ids[i];
        if (id < 0 || id >= rows_) { *err = "embed row store: token id " + std::to_string(id) + " outside the table"; return false; }
        const int s = lru_get(id);
        if (s >= 0) { memcpy(out + (size_t)i * row_bytes_, lru_.data() + (size_t)s * row_bytes_, row_bytes_); ++hits_; continue; }
        auto it = mi.find(id);
        if (it == mi.end()) { mi.emplace(id, (int)miss.size()); miss.push_back(id); where.push_back({i}); }
        else where[it->second].push_back(i);
    }
    std::vector<int> batch;
    for (size_t b = 0; b < miss.size(); b += qd_) {
        const size_t e = std::min(miss.size(), b + qd_);
        batch.assign(miss.begin() + b, miss.begin() + e);
        if (!read_batch(batch, err)) return false;
        for (size_t j = 0; j < batch.size(); ++j) {
            const uint8_t* row = scratch_ + j * SLOT + lead_[j];
            for (int i : where[b + j]) memcpy(out + (size_t)i * row_bytes_, row, row_bytes_);
            lru_put(batch[j], row);
        }
    }
    return true;
}
