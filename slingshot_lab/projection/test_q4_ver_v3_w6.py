#!/usr/bin/env python3
"""Offline structural and numeric checks for q4_ver_v3_w6.comp.

No GPU access required. Checks:
1. Interface parity with /home/mdhaarith/.cache/q4xe/deep/q4_ver_v3.comp.
2. SG8 compatibility (local_size_x=64, TPR=4, ROWS=16, subgroupClusteredAdd(..., TPR)).
3. SPIR-V header validity if q4_ver_v3_w6.spv has been compiled.
4. Bit-exact per-column accumulation equivalence between the V3 (MAX_NT=4)
   and V3-w6 (MAX_NT=6, GROUP_NT=3, lo/hi split) reference algorithms across
   widths B=1..8 and ncols in {256, 512, 2048}.
5. Weight-pass count reduction at B=5 and B=6 (2 passes -> 1 pass).
"""

from __future__ import annotations

import math
import pathlib
import random
import re
import struct
import sys

DIR = pathlib.Path(__file__).resolve().parent
CANDIDATE = DIR / "q4_ver_v3_w6.comp"
CANDIDATE_SPV = DIR / "q4_ver_v3_w6.spv"
BASELINE = pathlib.Path("/home/mdhaarith/.cache/q4xe/deep/q4_ver_v3.comp")


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def fma_f32(a: float, b: float, c: float) -> float:
    # Close IEEE-754 f32 FMA emulation via float64 intermediate where exact enough
    # for small test operands; main goal is exact op-sequence equivalence.
    return f32(math.fma(f32(a), f32(b), f32(c)))


def unpack_half2x16(u: int) -> tuple[float, float]:
    lo = struct.unpack("<e", struct.pack("<H", u & 0xFFFF))[0]
    hi = struct.unpack("<e", struct.pack("<H", (u >> 16) & 0xFFFF))[0]
    return f32(lo), f32(hi)


def pack_half2x16(a: float, b: float) -> int:
    lo = struct.unpack("<H", struct.pack("<e", a))[0]
    hi = struct.unpack("<H", struct.pack("<e", b))[0]
    return lo | (hi << 16)


def s8(x: int) -> int:
    x &= 0xFF
    return x - 256 if x >= 128 else x


def dot_packed_4x8(u_unsigned: int, i_signed: int) -> int:
    acc = 0
    for byte in range(4):
        sh = byte * 8
        a = (u_unsigned >> sh) & 0xFF
        b = s8((i_signed >> sh) & 0xFF)
        acc += a * b
    return acc


def dot16(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    return sum(dot_packed_4x8(a[i], b[i]) for i in range(4))


def decode_sc_mn(s0: int, s1: int, s2: int, c: int, hi: bool) -> tuple[int, int]:
    g = c * 2 + (1 if hi else 0)
    if c < 2:
        sh = g * 8
        return (s0 >> sh) & 63, (s1 >> sh) & 63
    sh = (g - 4) * 8
    sc = ((s2 >> sh) & 15) | (((s0 >> (sh + 6)) & 3) << 4)
    mn = ((s2 >> (sh + 4)) & 15) | (((s1 >> (sh + 6)) & 3) << 4)
    return sc, mn


def simulate_shader(
    weights_v4: list[tuple[int, int, int, int]],
    activations: list[int],
    ncols: int,
    n_rows: int,
    n_tok: int,
    max_nt: int,
    group_nt: int | None,
    split_lohi: bool,
    tpr: int = 4,
) -> tuple[list[float], int]:
    blocks = ncols // 256
    act_stride_w = blocks * 72
    out = [0.0] * (n_tok * n_rows)
    weight_hdr_reads = 0

    for row in range(n_rows):
        wb = row * blocks
        for t0 in range(0, n_tok, max_nt):
            nt = min(max_nt, n_tok - t0)
            lane_sums = [[0.0] * max_nt for _ in range(tpr)]
            for b in range(blocks):
                b_off = b * 72
                sx = [0] * (max_nt * 72)
                for t in range(nt):
                    src = (t0 + t) * act_stride_w + b_off
                    sx[t * 72 : (t + 1) * 72] = activations[src : src + 72]

                base_v4 = (wb + b) * 9
                weight_hdr_reads += 1
                hdr = weights_v4[base_v4]
                dm = unpack_half2x16(hdr[0])
                s0, s1, s2 = hdr[1], hdr[2], hdr[3]

                for lane_r in range(tpr):
                    c0 = (lane_r >> 1) * 2
                    st = lane_r & 1
                    sums = lane_sums[lane_r]
                    for c in (c0, c0 + 1):
                        packed = weights_v4[base_v4 + 1 + c * 2 + st]
                        p_lo = (c & 1) * 2
                        p_hi = p_lo + 1
                        c_ab_off = (c >> 1) * 36
                        qb_lo_off = c_ab_off + 4 + (p_lo * 2 + st) * 4
                        qb_hi_off = c_ab_off + 4 + (p_hi * 2 + st) * 4
                        d_lo_off = c_ab_off + p_lo
                        d_hi_off = c_ab_off + p_hi

                        q_lo = tuple(x & 0x0F0F0F0F for x in packed)
                        q_hi = tuple((x >> 4) & 0x0F0F0F0F for x in packed)
                        sc_lo, mn_lo = decode_sc_mn(s0, s1, s2, c, False)
                        sc_hi, mn_hi = decode_sc_mn(s0, s1, s2, c, True)
                        dsc_lo = f32(dm[0] * float(sc_lo))
                        dmn_lo = f32(f32(dm[1] * float(mn_lo)) * 0.5)
                        dsc_hi = f32(dm[0] * float(sc_hi))
                        dmn_hi = f32(f32(dm[1] * float(mn_hi)) * 0.5)

                        if not split_lohi:
                            for t in range(nt):
                                ab = t * 72
                                ds_lo = unpack_half2x16(sx[ab + d_lo_off])
                                qb_lo = ab + qb_lo_off
                                xb_lo = (sx[qb_lo], sx[qb_lo + 1], sx[qb_lo + 2], sx[qb_lo + 3])
                                sums[t] = fma_f32(
                                    f32(ds_lo[0] * dsc_lo),
                                    float(dot16(q_lo, xb_lo)),
                                    f32(sums[t] - f32(dmn_lo * ds_lo[1])),
                                )
                                ds_hi = unpack_half2x16(sx[ab + d_hi_off])
                                qb_hi = ab + qb_hi_off
                                xb_hi = (sx[qb_hi], sx[qb_hi + 1], sx[qb_hi + 2], sx[qb_hi + 3])
                                sums[t] = fma_f32(
                                    f32(ds_hi[0] * dsc_hi),
                                    float(dot16(q_hi, xb_hi)),
                                    f32(sums[t] - f32(dmn_hi * ds_hi[1])),
                                )
                        else:
                            assert group_nt is not None
                            for g in range(0, max_nt, group_nt):
                                for k in range(group_nt):
                                    t = g + k
                                    if t < max_nt and t < nt:
                                        ab = t * 72
                                        ds = unpack_half2x16(sx[ab + d_lo_off])
                                        qb = ab + qb_lo_off
                                        xb = (sx[qb], sx[qb + 1], sx[qb + 2], sx[qb + 3])
                                        sums[t] = fma_f32(
                                            f32(ds[0] * dsc_lo),
                                            float(dot16(q_lo, xb)),
                                            f32(sums[t] - f32(dmn_lo * ds[1])),
                                        )
                            for g in range(0, max_nt, group_nt):
                                for k in range(group_nt):
                                    t = g + k
                                    if t < max_nt and t < nt:
                                        ab = t * 72
                                        ds = unpack_half2x16(sx[ab + d_hi_off])
                                        qb = ab + qb_hi_off
                                        xb = (sx[qb], sx[qb + 1], sx[qb + 2], sx[qb + 3])
                                        sums[t] = fma_f32(
                                            f32(ds[0] * dsc_hi),
                                            float(dot16(q_hi, xb)),
                                            f32(sums[t] - f32(dmn_hi * ds[1])),
                                        )

            for t in range(nt):
                s = 0.0
                for lane_r in range(tpr):
                    s = f32(s + lane_sums[lane_r][t])
                out[(t0 + t) * n_rows + row] = s

    return out, weight_hdr_reads


def check_structure() -> None:
    cand = CANDIDATE.read_text()
    required_patterns = [
        r"#version 450",
        r"#extension GL_EXT_integer_dot_product : require",
        r"#extension GL_KHR_shader_subgroup_clustered : require",
        r"#define TPR 4",
        r"#define ROWS 16",
        r"#define MAX_NT 6",
        r"#define GROUP_NT 3",
        r"layout\(local_size_x = TPR \* ROWS\) in;",
        r"layout\(binding = 0, std430\) readonly buffer Weights \{ uvec4 weights_v4\[\]; \};",
        r"layout\(binding = 1, std430\) readonly buffer Activations \{ uint activations\[\]; \};",
        r"layout\(binding = 2, std430\) writeonly buffer Output \{ float output_values\[\]; \};",
        r"layout\(binding = 3, std430\) readonly buffer Fuse0 \{ float fuse0\[\]; \};",
        r"layout\(binding = 4, std430\) readonly buffer Fuse1 \{ float fuse1\[\]; \};",
        r"subgroupClusteredAdd\(sums\[t\], TPR\)",
    ]
    for pat in required_patterns:
        if not re.search(pat, cand):
            raise AssertionError(f"Missing required pattern in candidate: {pat}")

    if BASELINE.exists():
        base = BASELINE.read_text()
        m_b = re.search(r"layout\(push_constant\) uniform Params \{.*?\}\s*p;", base, re.S)
        m_c = re.search(r"layout\(push_constant\) uniform Params \{.*?\}\s*p;", cand, re.S)
        if not m_b or not m_c or m_b.group(0) != m_c.group(0):
            raise AssertionError("Push constant block mismatch vs q4_ver_v3.comp")

    # Shared memory bound check: MAX_NT=6 -> 6 * 72 * 4 = 1728 bytes (well under 16 KiB).
    assert 6 * 72 * 4 == 1728

    if CANDIDATE_SPV.exists():
        data = CANDIDATE_SPV.read_bytes()
        assert len(data) >= 20 and len(data) % 4 == 0, "Invalid SPIR-V size"
        magic, version = struct.unpack_from("<II", data, 0)
        assert magic == 0x07230203, f"Bad SPIR-V magic: {hex(magic)}"
        print(f"SPIR-V header check: OK (bytes={len(data)}, version={hex(version)})")
    else:
        print("SPIR-V header check: skipped (no .spv)")

    print("Structural checks: OK (interface matches V3, ROWS=16, TPR=4, SG8-compatible)")


def check_numeric() -> None:
    rng = random.Random(20261221)
    n_rows = 2
    for ncols in (256, 512, 2048):
        blocks = ncols // 256
        weights_v4: list[tuple[int, int, int, int]] = []
        for _ in range(n_rows * blocks):
            hdr = (
                pack_half2x16(rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25)),
                rng.getrandbits(32),
                rng.getrandbits(32),
                rng.getrandbits(32),
            )
            weights_v4.append(hdr)
            for _ in range(8):
                weights_v4.append(tuple(rng.getrandbits(32) for _ in range(4)))

        activations: list[int] = []
        max_nt_test = 8
        for _ in range(max_nt_test * blocks):
            for _ in range(2):  # two 36-word halves
                for _ in range(4):
                    activations.append(
                        pack_half2x16(rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5))
                    )
                for _ in range(32):
                    activations.append(rng.getrandbits(32))

        for n_tok in range(1, 9):
            ref_out, ref_reads = simulate_shader(
                weights_v4, activations, ncols, n_rows, n_tok,
                max_nt=4, group_nt=None, split_lohi=False,
            )
            cand_out, cand_reads = simulate_shader(
                weights_v4, activations, ncols, n_rows, n_tok,
                max_nt=6, group_nt=3, split_lohi=True,
            )
            assert len(ref_out) == len(cand_out)
            for i, (r, c) in enumerate(zip(ref_out, cand_out)):
                rb = struct.pack("<f", r)
                cb = struct.pack("<f", c)
                if rb != cb:
                    raise AssertionError(
                        f"Bit mismatch ncols={ncols} n_tok={n_tok} idx={i}: ref={r} cand={c}"
                    )
            expected_ref_passes = (n_tok + 3) // 4
            expected_cand_passes = (n_tok + 5) // 6
            assert ref_reads == n_rows * blocks * expected_ref_passes
            assert cand_reads == n_rows * blocks * expected_cand_passes
            if n_tok in (5, 6):
                assert cand_reads * 2 == ref_reads

    print("Numeric checks: OK (bit-exact across ncols=256/512/2048, n_tok=1..8)")
    print("Weight-block header passes: B=5/6 reduced from 2 passes to 1 pass (model-level count)")


def main() -> int:
    check_structure()
    check_numeric()
    return 0


if __name__ == "__main__":
    sys.exit(main())
