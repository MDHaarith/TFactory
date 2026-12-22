#pragma once
// Expert-only LRU cache + async O_DIRECT prefetch thread pool for MoE GGUF shards.
// Keeps dense backbone + lm_head (~1.38 GiB for Qwen4-35B-A3B Q2_K) resident in RAM
// while bounding MoE expert RAM (_exps = 10.86 GiB) to a configurable slot budget.
//
// Honest hardware note (measured on i5-1155G7 / DDR4-3200 / WD Green SN350):
//   - DDR4-3200 sustained : ~40-44 GB/s (80-86% of 51.2 GB/s theoretical peak)
//   - SN350 O_DIRECT 8-thr: ~1.24 GB/s (~32x slower on cold expert misses)
// Use this for tight-RAM execution or models > RAM, NOT to beat full-RAM TPS.

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <list>
#include <mutex>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace slingshot {

struct ExpertKey {
    uint16_t layer;
    uint16_t expert;
    bool operator==(const ExpertKey & o) const noexcept {
        return layer == o.layer && expert == o.expert;
    }
};

struct ExpertKeyHash {
    size_t operator()(const ExpertKey & k) const noexcept {
        return (size_t(k.layer) << 16) | size_t(k.expert);
    }
};

struct ExpertExtent {
    int      fd      = -1;
    uint64_t off     = 0;   // 4096-aligned start offset in shard
    uint64_t len     = 0;   // 4096-aligned read length
    uint32_t pad     = 0;   // offset inside aligned buffer to tensor bytes
    uint32_t raw_len = 0;   // exact expert byte size
};

struct ExpertBundleLoc {
    ExpertExtent gate;
    ExpertExtent up;
    ExpertExtent down;
};

struct ExpertCacheStats {
    uint64_t hits       = 0;
    uint64_t misses     = 0;
    uint64_t prefetched = 0;
    uint64_t pf_hits    = 0;
    uint64_t bytes_read = 0;
    uint64_t evictions  = 0;
    double   hit_rate() const noexcept {
        const uint64_t tot = hits + misses;
        return tot ? double(hits) / double(tot) : 0.0;
    }
};

class ExpertLRUCache {
public:
    ExpertLRUCache(size_t max_slots, size_t slot_bytes, int n_prefetch_threads = 4, bool use_o_direct = false)
        : max_slots_(std::max<size_t>(1, max_slots)),
          slot_bytes_((slot_bytes + 4095u) & ~size_t(4095u)),
          use_o_direct_(use_o_direct) {
        pool_.resize(max_slots_);
        free_slots_.reserve(max_slots_);
        for (size_t i = 0; i < max_slots_; ++i) {
            void * ptr = mmap(nullptr, slot_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (ptr == MAP_FAILED) ptr = nullptr;
            pool_[i] = static_cast<uint8_t *>(ptr);
            free_slots_.push_back(i);
        }
        int nt = std::max(0, n_prefetch_threads);
        for (int i = 0; i < nt; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }

    ~ExpertLRUCache() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto & t : workers_) if (t.joinable()) t.join();
        for (uint8_t * ptr : pool_) if (ptr) munmap(ptr, slot_bytes_);
    }

    ExpertLRUCache(const ExpertLRUCache &) = delete;
    ExpertLRUCache & operator=(const ExpertLRUCache &) = delete;

    void register_bundle(uint16_t layer, uint16_t expert, const ExpertBundleLoc & loc) {
        std::lock_guard<std::mutex> lk(mu_);
        locs_[{layer, expert}] = loc;
    }

    // Queue non-blocking background prefetch of predicted experts (e.g., from previous layer or draft).
    void prefetch_async(uint16_t layer, const std::vector<uint16_t> & experts) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (uint16_t e : experts) {
                ExpertKey k{layer, e};
                if (map_.count(k) || inflight_.count(k) || !locs_.count(k)) continue;
                inflight_[k] = true;
                queue_.push_back(k);
            }
        }
        cv_.notify_all();
    }

    // Fetch expert bundle synchronously if not yet cached; returns pointer to contiguous aligned slot.
    // Returns nullptr if key is unregistered or allocation failed.
    const uint8_t * get(uint16_t layer, uint16_t expert) {
        ExpertKey k{layer, expert};
        ExpertBundleLoc loc{};
        size_t slot = 0;
        bool need_read = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = map_.find(k);
            if (it != map_.end()) {
                lru_.splice(lru_.begin(), lru_, it->second.lru_it);
                stats_.hits++;
                if (it->second.from_prefetch) {
                    stats_.pf_hits++;
                    it->second.from_prefetch = false;
                }
                return pool_[it->second.slot];
            }
            auto lit = locs_.find(k);
            if (lit == locs_.end()) return nullptr;
            loc = lit->second;
            stats_.misses++;
            slot = acquire_slot_locked();
            need_read = true;
        }

        uint8_t * dst = pool_[slot];
        uint64_t br = need_read ? read_bundle(loc, dst) : 0;

        {
            std::lock_guard<std::mutex> lk(mu_);
            stats_.bytes_read += br;
            auto it = map_.find(k);
            if (it != map_.end()) {
                // Worker finished concurrently; return our spare slot.
                free_slots_.push_back(slot);
                lru_.splice(lru_.begin(), lru_, it->second.lru_it);
                return pool_[it->second.slot];
            }
            lru_.push_front(k);
            map_[k] = Entry{slot, lru_.begin(), false};
            inflight_.erase(k);
            return dst;
        }
    }

    ExpertCacheStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

    void wait_prefetch_idle() {
        std::unique_lock<std::mutex> lk(mu_);
        idle_cv_.wait(lk, [&]() { return queue_.empty() && active_workers_ == 0; });
    }

    bool use_o_direct() const noexcept { return use_o_direct_; }

private:
    struct Entry {
        size_t slot;
        std::list<ExpertKey>::iterator lru_it;
        bool from_prefetch;
    };

    size_t acquire_slot_locked() {
        if (!free_slots_.empty()) {
            size_t s = free_slots_.back();
            free_slots_.pop_back();
            return s;
        }
        ExpertKey victim = lru_.back();
        lru_.pop_back();
        auto vit = map_.find(victim);
        size_t s = vit->second.slot;
        map_.erase(vit);
        stats_.evictions++;
        return s;
    }

    static uint64_t read_one(const ExpertExtent & ex, uint8_t * dst) {
        if (ex.fd < 0 || ex.len == 0) return 0;
        uint64_t done = 0;
        while (done < ex.len) {
            ssize_t r = pread(ex.fd, dst + done, ex.len - done, off_t(ex.off + done));
            if (r <= 0) break;
            done += uint64_t(r);
        }
        return done;
    }

    uint64_t read_bundle(const ExpertBundleLoc & loc, uint8_t * dst) const {
        if (!dst) return 0;
        uint64_t br = 0;
        uint64_t off = 0;
        if (off + loc.gate.len <= slot_bytes_) { br += read_one(loc.gate, dst + off); off += loc.gate.len; }
        if (off + loc.up.len   <= slot_bytes_) { br += read_one(loc.up,   dst + off); off += loc.up.len; }
        if (off + loc.down.len <= slot_bytes_) { br += read_one(loc.down, dst + off); }
        return br;
    }

    void worker_loop() {
        for (;;) {
            ExpertKey k{};
            ExpertBundleLoc loc{};
            size_t slot = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) return;
                k = queue_.front();
                queue_.pop_front();
                if (map_.count(k) || !locs_.count(k)) {
                    inflight_.erase(k);
                    if (queue_.empty() && active_workers_ == 0) idle_cv_.notify_all();
                    continue;
                }
                loc = locs_[k];
                slot = acquire_slot_locked();
                active_workers_++;
            }

            uint64_t br = read_bundle(loc, pool_[slot]);

            {
                std::lock_guard<std::mutex> lk(mu_);
                stats_.bytes_read += br;
                if (map_.count(k)) {
                    free_slots_.push_back(slot);
                } else {
                    lru_.push_front(k);
                    map_[k] = Entry{slot, lru_.begin(), true};
                    stats_.prefetched++;
                }
                inflight_.erase(k);
                active_workers_--;
                if (queue_.empty() && active_workers_ == 0) idle_cv_.notify_all();
            }
        }
    }

    size_t max_slots_;
    size_t slot_bytes_;
    bool use_o_direct_;
    std::vector<uint8_t *> pool_;
    std::vector<size_t> free_slots_;
    std::list<ExpertKey> lru_;
    std::unordered_map<ExpertKey, Entry, ExpertKeyHash> map_;
    std::unordered_map<ExpertKey, ExpertBundleLoc, ExpertKeyHash> locs_;
    std::unordered_map<ExpertKey, bool, ExpertKeyHash> inflight_;
    std::deque<ExpertKey> queue_;
    std::vector<std::thread> workers_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable idle_cv_;
    int active_workers_ = 0;
    bool stop_ = false;
    ExpertCacheStats stats_;
};

} // namespace slingshot
