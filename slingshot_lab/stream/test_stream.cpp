#include "llama-mmap.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

static void fill_pattern(std::vector<uint8_t> & buf, size_t offset) {
    for (size_t i = 0; i < buf.size(); ++i) {
        size_t pos = offset + i;
        buf[i] = static_cast<uint8_t>((pos * 131u + (pos >> 8) * 17u + (pos >> 16) * 29u) & 0xFFu);
    }
}

static bool write_temp_file(const std::string & path, size_t total_size) {
    int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd == -1) {
        std::perror("open write");
        return false;
    }
    const size_t chunk = 1024 * 1024;
    std::vector<uint8_t> buf(chunk);
    for (size_t off = 0; off < total_size; off += chunk) {
        size_t n = std::min(chunk, total_size - off);
        buf.resize(n);
        fill_pattern(buf, off);
        size_t done = 0;
        while (done < n) {
            ssize_t w = ::write(fd, buf.data() + done, n - done);
            if (w <= 0) {
                std::perror("write");
                close(fd);
                return false;
            }
            done += static_cast<size_t>(w);
        }
    }
    fsync(fd);
    close(fd);
    return true;
}

static bool check_resident(int fd, size_t offset, size_t len, size_t page_size, size_t & resident_count, size_t & total_pages) {
    total_pages = len / page_size;
    resident_count = 0;
    if (total_pages == 0) {
        return true;
    }
    void * m = mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, static_cast<off_t>(offset));
    if (m == MAP_FAILED) {
        std::perror("mmap");
        return false;
    }
    std::vector<unsigned char> vec(total_pages, 0);
    int rc = mincore(m, len, vec.data());
    munmap(m, len);
    if (rc != 0) {
        std::perror("mincore");
        return false;
    }
    for (unsigned char b : vec) {
        if (b & 1u) {
            ++resident_count;
        }
    }
    return true;
}

static bool warm_range(int fd, size_t offset, size_t len) {
    std::vector<uint8_t> tmp(len);
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, tmp.data() + done, len - done, static_cast<off_t>(offset + done));
        if (r <= 0) {
            std::perror("pread warm");
            return false;
        }
        done += static_cast<size_t>(r);
    }
    return true;
}

static bool run_read_test(const std::string & path, size_t total_size, size_t page_size,
                          size_t warm_off, size_t warm_len,
                          bool use_raw_unsafe, bool expect_warm_kept) {
    // Drop only this synthetic temp file's cache before warming a known sub-range.
    int ctrl_fd = open(path.c_str(), O_RDONLY);
    if (ctrl_fd == -1) {
        std::perror("open ctrl");
        return false;
    }
    posix_fadvise(ctrl_fd, 0, static_cast<off_t>(total_size), POSIX_FADV_DONTNEED);
    if (!warm_range(ctrl_fd, warm_off, warm_len)) {
        close(ctrl_fd);
        return false;
    }

    size_t warm_before = 0, warm_pages = 0;
    if (!check_resident(ctrl_fd, warm_off, warm_len, page_size, warm_before, warm_pages)) {
        close(ctrl_fd);
        return false;
    }
    if (warm_before != warm_pages) {
        std::fprintf(stderr, "FAIL: warm range not fully resident before test (%zu/%zu)\n", warm_before, warm_pages);
        close(ctrl_fd);
        return false;
    }

    // Read > 8 MiB through llama_file with direct I/O enabled.
    llama_file f(path.c_str(), "rb", true);
    if (!f.has_direct_io()) {
        std::fprintf(stderr, "NOTE: direct I/O not active on %s (alignment=%zu)\n", path.c_str(), f.read_alignment());
    }

    std::vector<uint8_t> got(total_size, 0);
    if (use_raw_unsafe) {
        const size_t align = std::max<size_t>(f.read_alignment(), page_size);
        void * aligned_buf = nullptr;
        if (posix_memalign(&aligned_buf, align, total_size) != 0) {
            std::fprintf(stderr, "FAIL: posix_memalign\n");
            close(ctrl_fd);
            return false;
        }
        f.seek(0, SEEK_SET);
        f.read_raw_unsafe(aligned_buf, total_size);
        std::memcpy(got.data(), aligned_buf, total_size);
        std::free(aligned_buf);
    } else {
        f.seek(0, SEEK_SET);
        f.read_raw(got.data(), total_size);
    }

    // Verify byte-for-byte match.
    std::vector<uint8_t> expected(total_size);
    fill_pattern(expected, 0);
    if (std::memcmp(got.data(), expected.data(), total_size) != 0) {
        for (size_t i = 0; i < total_size; ++i) {
            if (got[i] != expected[i]) {
                std::fprintf(stderr, "FAIL: byte mismatch at offset %zu (got=0x%02x exp=0x%02x)\n",
                             i, got[i], expected[i]);
                break;
            }
        }
        close(ctrl_fd);
        return false;
    }

    size_t warm_after = 0;
    if (!check_resident(ctrl_fd, warm_off, warm_len, page_size, warm_after, warm_pages)) {
        close(ctrl_fd);
        return false;
    }

    size_t cold_off = 2 * 1024 * 1024;
    size_t cold_len = 1024 * 1024;
    size_t cold_after = 0, cold_pages = 0;
    if (!check_resident(ctrl_fd, cold_off, cold_len, page_size, cold_after, cold_pages)) {
        close(ctrl_fd);
        return false;
    }
    close(ctrl_fd);

    if (expect_warm_kept && warm_after != warm_pages) {
        std::fprintf(stderr, "FAIL: pre-warmed pages evicted (%zu/%zu kept)\n", warm_after, warm_pages);
        return false;
    }

    std::printf("PASS [%s]: %zu bytes exact, warm=%zu/%zu kept, sample_cold_after=%zu/%zu\n",
                use_raw_unsafe ? "read_raw_unsafe" : "read_raw",
                total_size, warm_after, warm_pages, cold_after, cold_pages);
    return true;
}

int main(int argc, char ** argv) {
    const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const size_t total_size = 12 * 1024 * 1024; // > 8 MiB to test multi-chunk splitting
    const size_t warm_off = 9 * 1024 * 1024;    // inside second 8 MiB chunk
    const size_t warm_len = 1024 * 1024;

    const std::string dir = (argc > 1 && argv[1][0] != '\0') ? argv[1] : "/tmp";
    std::string tmpl = dir + "/slingshot_stream_test_XXXXXX";
    std::vector<char> tmpl_buf(tmpl.begin(), tmpl.end());
    tmpl_buf.push_back('\0');
    int tmp_fd = mkstemp(tmpl_buf.data());
    if (tmp_fd == -1) {
        std::perror("mkstemp");
        return 1;
    }
    close(tmp_fd);
    std::string path(tmpl_buf.data());

    bool ok = write_temp_file(path, total_size);
    if (ok) {
        // 1. Default (opt-out) behavior.
        unsetenv("SLINGSHOT_STREAM_ENABLE");
        unsetenv("SLINGSHOT_STREAM_PATHS");
        std::printf("--- Case 1: opt-out ---\n");
        ok = run_read_test(path, total_size, page_size, warm_off, warm_len, false, true);
    }
    if (ok) {
        // 2. Opt-in set, but path NOT in whitelist -> inactive.
        setenv("SLINGSHOT_STREAM_ENABLE", "1", 1);
        setenv("SLINGSHOT_STREAM_PATHS", "/nonexistent/other_shard.gguf", 1);
        setenv("SLINGSHOT_STREAM_DEBUG", "1", 1);
        std::printf("--- Case 2: enabled, non-whitelisted path ---\n");
        ok = run_read_test(path, total_size, page_size, warm_off, warm_len, false, true);
    }
    if (ok) {
        // 3. Opt-in + whitelisted absolute path via read_raw (12 MiB split into 8 + 4 MiB).
        setenv("SLINGSHOT_STREAM_ENABLE", "1", 1);
        setenv("SLINGSHOT_STREAM_PATHS", path.c_str(), 1);
        setenv("SLINGSHOT_STREAM_CHUNK_BYTES", "4194304", 1); // 4 MiB chunks
        setenv("SLINGSHOT_STREAM_DEBUG", "1", 1);
        std::printf("--- Case 3: enabled + whitelisted (read_raw, 4 MiB chunks) ---\n");
        ok = run_read_test(path, total_size, page_size, warm_off, warm_len, false, true);
    }
    if (ok) {
        // 4. Opt-in + whitelisted absolute path via read_raw_unsafe (default 8 MiB max chunk).
        unsetenv("SLINGSHOT_STREAM_CHUNK_BYTES");
        setenv("SLINGSHOT_STREAM_ENABLE", "1", 1);
        setenv("SLINGSHOT_STREAM_PATHS", path.c_str(), 1);
        setenv("SLINGSHOT_STREAM_DEBUG", "1", 1);
        std::printf("--- Case 4: enabled + whitelisted (read_raw_unsafe, 8 MiB max chunk) ---\n");
        ok = run_read_test(path, total_size, page_size, warm_off, warm_len, true, true);
    }

    unlink(path.c_str());
    return ok ? 0 : 1;
}
