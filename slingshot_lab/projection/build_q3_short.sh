#!/usr/bin/env bash
set -euo pipefail

# Reproducibly compile q3_short.comp -> q3_short.spv (K=512, SHX=1, TPR=4, ROWS=16, TK=8).
# Runs spirv-val if available. No GPU calls.

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${DIR}/q3_short.comp"
OUT="${DIR}/q3_short.spv"

DEFS=(-DTPR=4 -DROWS=16 -DMAX_BN=32 -DTK=8 -DSHX=1)

if [[ -n "${GLSLC:-}" ]]; then
    "${GLSLC}" --target-env=vulkan1.3 -O "${DEFS[@]}" "${SRC}" -o "${OUT}"
elif command -v glslc >/dev/null 2>&1; then
    glslc --target-env=vulkan1.3 -O "${DEFS[@]}" "${SRC}" -o "${OUT}"
elif [[ -x "/home/mdhaarith/.cache/q4xe/usr/bin/glslc" ]]; then
    /home/mdhaarith/.cache/q4xe/usr/bin/glslc --target-env=vulkan1.3 -O "${DEFS[@]}" "${SRC}" -o "${OUT}"
elif command -v glslangValidator >/dev/null 2>&1; then
    glslangValidator -V --target-env vulkan1.3 "${DEFS[@]}" -o "${OUT}" "${SRC}"
else
    echo "ERROR: neither glslc nor glslangValidator found" >&2
    exit 1
fi

SIZE_BYTES=$(wc -c < "${OUT}")
echo "q3_short.spv: ${SIZE_BYTES} bytes"
if (( SIZE_BYTES >= 131072 )); then
    echo "ERROR: q3_short.spv exceeds 128 KiB limit (${SIZE_BYTES} bytes)" >&2
    exit 1
fi
sha256sum "${SRC}" "${OUT}"

if command -v spirv-val >/dev/null 2>&1; then
    spirv-val --target-env vulkan1.3 "${OUT}"
    echo "spirv-val: OK"
else
    echo "spirv-val: not installed (skipped)"
fi
