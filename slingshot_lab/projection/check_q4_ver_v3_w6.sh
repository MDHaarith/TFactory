#!/usr/bin/env bash
set -euo pipefail

# Compile and sanity-check the isolated Q4_K V3 width-5/6 projection shader.
# No GPU calls are performed.

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${DIR}/q4_ver_v3_w6.comp"
OUT="${DIR}/q4_ver_v3_w6.spv"

GLSLC="${GLSLC:-}"
if [[ -z "${GLSLC}" ]]; then
    if command -v glslc >/dev/null 2>&1; then
        GLSLC="$(command -v glslc)"
    elif [[ -x "/home/mdhaarith/.cache/q4xe/usr/bin/glslc" ]]; then
        GLSLC="/home/mdhaarith/.cache/q4xe/usr/bin/glslc"
    fi
fi

if [[ -n "${GLSLC}" ]]; then
    echo "Using glslc: ${GLSLC}"
    "${GLSLC}" --target-env=vulkan1.3 -O \
        -DTPR=4 -DROWS=16 -DMAX_NT=6 -DGROUP_NT=3 \
        "${SRC}" -o "${OUT}"
    ls -lh "${OUT}"
    sha256sum "${SRC}" "${OUT}"
    if command -v spirv-val >/dev/null 2>&1; then
        spirv-val --target-env vulkan1.3 "${OUT}"
        echo "spirv-val: OK"
    else
        echo "spirv-val: not available (skipped)"
    fi
else
    echo "glslc: not available (compilation skipped)"
fi

echo "Running offline structural/numeric tests..."
python3 "${DIR}/test_q4_ver_v3_w6.py"
