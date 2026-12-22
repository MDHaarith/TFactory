#include "expert_cache.hpp"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

int main() {
    // Create a tiny temp shard with 8 synthetic 4096B expert blocks.
    char tmpl[] = "/tmp/expcache_test_XXXXXX";
    int fd = mkstemp(tmpl);
    assert(fd >= 0);
    unlink(tmpl);

    const size_t blk = 4096;
    std::vector<uint8_t> buf(blk * 8);
    for (size_t e = 0; e < 8; ++e) std::memset(buf.data() + e * blk, int(0x10 + e), blk);
    ssize_t wr = write(fd, buf.data(), buf.size());
    assert(wr == ssize_t(buf.size()));

    slingshot::ExpertLRUCache cache(/*max_slots=*/3, /*slot_bytes=*/blk, /*n_prefetch_threads=*/2);
    for (uint16_t e = 0; e < 8; ++e) {
        slingshot::ExpertBundleLoc loc{};
        loc.gate = { fd, e * blk, blk, 0, blk };
        cache.register_bundle(0, e, loc);
    }

    // 1. Cold fetch -> miss
    const uint8_t * p0 = cache.get(0, 0);
    assert(p0 && p0[0] == 0x10);
    assert(cache.stats().misses == 1 && cache.stats().hits == 0);

    // 2. Repeat fetch -> hit
    const uint8_t * p0b = cache.get(0, 0);
    assert(p0b == p0);
    assert(cache.stats().hits == 1);

    // 3. Async prefetch experts 1 and 2 -> prefetch hits on get!
    cache.prefetch_async(0, {1, 2});
    cache.wait_prefetch_idle();
    assert(cache.stats().prefetched == 2);
    const uint8_t * p1 = cache.get(0, 1);
    const uint8_t * p2 = cache.get(0, 2);
    assert(p1 && p1[0] == 0x11 && p2 && p2[0] == 0x12);
    assert(cache.stats().pf_hits == 2);

    // 4. Fetch expert 3 -> evicts LRU (expert 0) cleanly!
    const uint8_t * p3 = cache.get(0, 3);
    assert(p3 && p3[0] == 0x13);
    assert(cache.stats().evictions == 1);

    // 5. Re-fetch expert 0 -> miss + eviction
    const uint8_t * p0c = cache.get(0, 0);
    assert(p0c && p0c[0] == 0x10);
    assert(cache.stats().evictions == 2 && cache.stats().misses == 3);

    close(fd);
    auto st = cache.stats();
    std::printf("EXPERT_CACHE_TEST PASS hits=%llu misses=%llu pf=%llu pf_hits=%llu evict=%llu bytes=%llu\n",
                (unsigned long long)st.hits, (unsigned long long)st.misses,
                (unsigned long long)st.prefetched, (unsigned long long)st.pf_hits,
                (unsigned long long)st.evictions, (unsigned long long)st.bytes_read);
    return 0;
}
