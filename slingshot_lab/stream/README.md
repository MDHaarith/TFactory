# Isolated Linux Shard Streaming (`libllama.so.1`)

Opt-in bounded streaming for `llama_file` direct I/O reads on Linux (specifically targeting Btrfs `compress=zstd` caching `O_DIRECT` reads where `RWF_DONTCACHE` returns `EOPNOTSUPP`).

Builds **only** a patched copy of `llama-mmap.cpp` and relinks a private `libllama.so.1.1.1` in `/home/mdhaarith/.cache/q4xe/slingshot_lab_build/stream/` using existing object files via `ninja-build -t commands`. Never modifies `/home/mdhaarith/.cache/q4xe/slingshot_llama` or its build directory.

## Files

- `llama-mmap.cpp.patch` — unified diff applied to a private copy of `src/llama-mmap.cpp`.
- `build_stream.py` — single-threaded (`-j1`) patch, compile, and relink helper.
- `test_stream.cpp` — synthetic 12 MiB temp-file verification test (no model files, no GPU).

## Behavior

Inactive unless **both** `SLINGSHOT_STREAM_ENABLE=1` and a whitelist of absolute paths in `SLINGSHOT_STREAM_PATHS` are set, and the file is opened with `O_DIRECT` (`use_direct_io=true`, `alignment > 1`).

When active for a matching canonical path:
- Splits direct I/O reads in `read_raw_unsafe` (also used by `read_raw`/`read_aligned_chunk` and `llama-model-loader.cpp`) into chunks capped at **8 MiB** (aligned down to `st_blksize`). Caps the `read_aligned_chunk` staging buffer to the same chunk size.
- Before each chunk read of at least 1 MiB, checks `/proc/meminfo` `MemFree:` and paces with bounded sleeps if below threshold (tiny metadata reads are never paced). No global cache flush.
- Before each chunk read, snapshots page cache residency of complete in-file pages covered by that chunk using `mmap(PROT_READ, MAP_SHARED)` + `mincore()` + `munmap()`.
- After each chunk read succeeds, calls `posix_fadvise(fd, off, len, POSIX_FADV_DONTNEED)` **only** on contiguous runs of previously cold complete clean pages within the bytes actually read. Pre-existing resident pages are never passed to `posix_fadvise`.
- Preserves direct I/O fallback semantics on `EFAULT`/`EINVAL`/`EIO` (disables streaming on fallback).

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `SLINGSHOT_STREAM_ENABLE` | unset | Must be `1` to enable streaming. |
| `SLINGSHOT_STREAM_PATHS` | unset | Required colon-separated whitelist of absolute shard paths (canonicalized with `realpath`). |
| `SLINGSHOT_STREAM_CHUNK_BYTES` | `8388608` | Max aligned chunk size in bytes (clamped to `[st_blksize, 8 MiB]`). |
| `SLINGSHOT_STREAM_MIN_FREE_MIB` | `512` | Pace before each chunk `>= 1 MiB` when `MemFree` is below this many MiB (`0` disables pacing). |
| `SLINGSHOT_STREAM_PACE_MS` | `25` | Sleep duration per pacing step in milliseconds. |
| `SLINGSHOT_STREAM_MAX_PACE_MS` | `4` | Max total pacing pause per chunk (`>= 1 MiB`) in milliseconds. |
| `SLINGSHOT_STREAM_DEBUG` | unset | Set to `1` to log enable/summary lines (`chunks`, `dropped_pages`, `kept_hot_pages`, `pace_events`). |

## Build

```bash
python3 slingshot_lab/stream/build_stream.py
```

Outputs `/home/mdhaarith/.cache/q4xe/slingshot_lab_build/stream/libllama.so.1.1.1` (plus `libllama.so.1` and `libllama.so` symlinks).

## Synthetic Test

```bash
/usr/bin/c++ -O2 -std=c++17 -Wall -Wextra \
  -I/home/mdhaarith/.cache/q4xe/slingshot_llama/src \
  -I/home/mdhaarith/.cache/q4xe/slingshot_llama/include \
  -I/home/mdhaarith/.cache/q4xe/slingshot_llama/ggml/include \
  slingshot_lab/stream/test_stream.cpp \
  -L/home/mdhaarith/.cache/q4xe/slingshot_lab_build/stream \
  -Wl,-rpath,/home/mdhaarith/.cache/q4xe/slingshot_lab_build/stream \
  -Wl,-rpath,/home/mdhaarith/.cache/q4xe/slingshot_llama/build/bin \
  -lllama \
  -o /home/mdhaarith/.cache/q4xe/slingshot_lab_build/stream/test_stream

/home/mdhaarith/.cache/q4xe/slingshot_lab_build/stream/test_stream \
  /home/mdhaarith/.cache/q4xe/slingshot_lab_build/stream
```

## Runtime Usage

Prepend the private build directory to `LD_LIBRARY_PATH`:

```bash
LD_LIBRARY_PATH=/home/mdhaarith/.cache/q4xe/slingshot_lab_build/stream:$LD_LIBRARY_PATH \
SLINGSHOT_STREAM_ENABLE=1 \
SLINGSHOT_STREAM_PATHS=/abs/path/to/shard-00001.gguf:/abs/path/to/shard-00002.gguf \
SLINGSHOT_STREAM_DEBUG=1 \
<command>
```
