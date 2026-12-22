#!/usr/bin/env python3
"""CPU-only deterministic numeric equivalence fixture for q3_short.comp.

Compares the singleton (cnt == 1) direct addressing/math path against the
original q3_grouped_id.comp SHX=1 TPR=4 ROWS=16 TK=8 addressing/math path on
actual packed Q3_K rows (K=512, 2 superblocks/row), covering:
  - all 8 slots (0..7)
  - stride ne11 values 1 and 8
  - expert ids including 0, 17, 127, 255
  - partial row counts (e.g., M=19 with ROWS=16)
"""

from __future__ import annotations

import math
import random
import struct
import sys

BLOCK_BYTES = 110
K = 512
BLOCKS = K // 256  # 2
TPR = 4
ROWS = 16
MAX_BN = 32
TK = 8


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def unpack_half2x16(u32: int) -> tuple[float, float]:
    lo = struct.unpack("<e", struct.pack("<H", u32 & 0xFFFF))[0]
    hi = struct.unpack("<e", struct.pack("<H", (u32 >> 16) & 0xFFFF))[0]
    return float(lo), float(hi)


def pack_f16(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", val))[0]


def u32_from_words(words: list[int], byte_addr: int, shifted: bool) -> int:
    w = byte_addr >> 2
    lo = words[w]
    if shifted:
        return ((lo >> 16) | (words[w + 1] << 16)) & 0xFFFFFFFF
    return lo & 0xFFFFFFFF


def uvec4_from_words(words: list[int], byte_addr: int, shifted: bool) -> tuple[int, int, int, int]:
    w = byte_addr >> 2
    lo = [words[w + i] for i in range(4)]
    if shifted:
        hi = [lo[1], lo[2], lo[3], words[w + 4]]
        return tuple(((lo[i] >> 16) | (hi[i] << 16)) & 0xFFFFFFFF for i in range(4))  # type: ignore[return-value]
    return tuple(x & 0xFFFFFFFF for x in lo)  # type: ignore[return-value]


def dot_packed_4x8(a_u32: int, b_i32: int) -> int:
    acc = 0
    for shift in (0, 8, 16, 24):
        ab = (a_u32 >> shift) & 0xFF
        bb = (b_i32 >> shift) & 0xFF
        sa = ab - 256 if ab >= 128 else ab
        sb = bb - 256 if bb >= 128 else bb
        acc += sa * sb
    return acc


def dot16(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    return sum(dot_packed_4x8(a[i], b[i]) for i in range(4))


def eval_q3_plane(
    weights: list[int],
    addr: int,
    shifted: bool,
    hb: int,
    st: int,
    ab_off: int,
    get_act_word,
    acc: float,
) -> float:
    s0 = u32_from_words(weights, addr + 96, shifted)
    s1 = u32_from_words(weights, addr + 100, shifted)
    s2 = u32_from_words(weights, addr + 104, shifted)
    dw = weights[(addr + 108) >> 2]
    d = unpack_half2x16(dw)[1 if shifted else 0]

    stripe = st * 16
    qs_raw = uvec4_from_words(weights, addr + 32 + hb * 32 + stripe, shifted)
    hm_raw = uvec4_from_words(weights, addr + stripe, shifted)
    s_lo_w = s0 if hb == 0 else (s0 >> 4)
    s_lo_w2 = s1 if hb == 0 else (s1 >> 4)

    for plane in range(4):
        l = hb * 8 + plane * 2 + st
        q = []
        for i in range(4):
            qv = ((qs_raw[i] >> (plane * 2)) & 0x03030303) | (
                ((hm_raw[i] >> (hb * 4 + plane)) & 0x01010101) << 2
            )
            qv = (((qv ^ 0x80808080) - 0x04040404) ^ 0x80808080) & 0xFFFFFFFF
            q.append(qv)
        bidx = l & 7
        lo_word = s_lo_w if bidx < 4 else s_lo_w2
        lo = (lo_word >> ((bidx & 3) * 8)) & 15
        hi = (s2 >> ((l & 3) * 8 + (l >> 2) * 2)) & 3
        dsc = f32(d * float(int(lo | (hi << 4)) - 32))
        qb_off = ab_off + 4 + bidx * 4
        d_off = ab_off + plane
        d_b = unpack_half2x16(get_act_word(d_off))[0]
        xb = tuple(get_act_word(qb_off + i) for i in range(4))
        prod = f32(d_b * dsc)
        acc = f32(math.fma(prod, float(dot16(tuple(q), xb)), acc))  # type: ignore[arg-type]
    return acc


def run_original_tile(
    weights: list[int],
    activations: list[int],
    row_map: list[int],
    p: dict[str, int],
    tile_idx: int,
    M: int,
) -> dict[int, float]:
    """Emulates q3_grouped_id.comp (SHX=1, TPR=4, ROWS=16, TK=8) for one tile."""
    expert = row_map[1 + 2 * tile_idx]
    cnt = row_map[2 + 2 * tile_idx]
    row_begin = tile_idx * MAX_BN

    sh_act = [0] * MAX_BN
    sh_dst = [0] * MAX_BN
    for i in range(cnt):
        packed = row_map[p["row_ids_offset"] + row_begin + i]
        slot = packed & 0xFFFF
        tok = packed >> 16
        sh_act[i] = ((slot % p["ne11"]) * p["stride_b"] + tok * p["batch_stride_b"]) // 128 * 36
        sh_dst[i] = slot * p["stride_d"] + tok * p["batch_stride_d"]

    out: dict[int, float] = {}
    num_wg_x = (M + ROWS - 1) // ROWS
    for wg_x in range(num_wg_x):
        for j0 in range(0, cnt, TK):
            ng = min(TK, cnt - j0)
            sx = [0] * (TK * 144)
            for i in range(ng * 144):
                t = i // 144
                off = i - t * 144
                sx[i] = activations[sh_act[j0 + t] + off]

            for local_row in range(ROWS):
                row = wg_x * ROWS + local_row
                if row >= M:
                    continue
                wb = row * BLOCKS + expert * (p["batch_stride_a"] // 256)
                sums = [[0.0] * ng for _ in range(TPR)]
                for lane_r in range(TPR):
                    hb = lane_r >> 1
                    st = lane_r & 1
                    for t in range(ng):
                        def get_sx(off: int, _t: int = t) -> int:
                            return sx[_t * 144 + off]
                        s = 0.0
                        s = eval_q3_plane(weights, wb * BLOCK_BYTES, False, hb, st, hb * 36, get_sx, s)
                        s = eval_q3_plane(weights, (wb + 1) * BLOCK_BYTES, True, hb, st, 72 + hb * 36, get_sx, s)
                        sums[lane_r][t] = s
                for t in range(ng):
                    total = f32(sum(sums[lane_r][t] for lane_r in range(TPR)))
                    out[sh_dst[j0 + t] + row] = total
    return out


def run_singleton_tile(
    weights: list[int],
    activations: list[int],
    row_map: list[int],
    p: dict[str, int],
    tile_idx: int,
    M: int,
) -> dict[int, float]:
    """Emulates q3_short.comp cnt == 1 fast path for one tile."""
    expert = row_map[1 + 2 * tile_idx]
    cnt = row_map[2 + 2 * tile_idx]
    assert cnt == 1
    row_begin = tile_idx * MAX_BN

    packed = row_map[p["row_ids_offset"] + row_begin]
    slot = packed & 0xFFFF
    tok = packed >> 16
    ab = ((slot % p["ne11"]) * p["stride_b"] + tok * p["batch_stride_b"]) // 128 * 36
    dst = slot * p["stride_d"] + tok * p["batch_stride_d"]

    out: dict[int, float] = {}
    num_wg_x = (M + ROWS - 1) // ROWS
    for wg_x in range(num_wg_x):
        for local_row in range(ROWS):
            row = wg_x * ROWS + local_row
            if row >= M:
                continue
            wb = row * BLOCKS + expert * (p["batch_stride_a"] // 256)
            lane_sums = [0.0] * TPR
            for lane_r in range(TPR):
                hb = lane_r >> 1
                st = lane_r & 1
                def get_direct(off: int) -> int:
                    return activations[ab + off]
                s = 0.0
                s = eval_q3_plane(weights, wb * BLOCK_BYTES, False, hb, st, hb * 36, get_direct, s)
                s = eval_q3_plane(weights, (wb + 1) * BLOCK_BYTES, True, hb, st, 72 + hb * 36, get_direct, s)
                lane_sums[lane_r] = s
            out[dst + row] = f32(sum(lane_sums))
    return out


def make_q3_weights(rng: random.Random, num_experts: int, M: int) -> tuple[list[int], int]:
    """Build deterministic packed Q3_K weight buffer for experts 0..num_experts-1."""
    batch_stride_a = M * K  # elements per expert
    total_blocks = num_experts * M * BLOCKS
    total_bytes = total_blocks * BLOCK_BYTES + 8
    buf = bytearray(total_bytes)
    for blk in range(total_blocks):
        base = blk * BLOCK_BYTES
        for i in range(108):
            buf[base + i] = rng.randrange(256)
        d = rng.uniform(-0.125, 0.125)
        struct.pack_into("<H", buf, base + 108, pack_f16(d))
    # Pad to 4-byte multiple
    while len(buf) % 4 != 0:
        buf.append(0)
    words = list(struct.unpack(f"<{len(buf) // 4}I", buf))
    return words, batch_stride_a


def make_activations(rng: random.Random, n_tokens: int, ne11: int) -> tuple[list[int], int, int]:
    """Build deterministic Q8_1-like packed activation buffer (144 uint32/row)."""
    stride_b = K
    batch_stride_b = ne11 * stride_b
    total_rows = n_tokens * ne11
    words = [0] * (total_rows * 144)
    for r in range(total_rows):
        base = r * 144
        for sb in range(4):  # 4 x 128-element blocks -> 4 x 36 words
            b = base + sb * 36
            for p_idx in range(4):
                d_b = rng.uniform(-0.5, 0.5)
                words[b + p_idx] = pack_f16(d_b)  # low f16 is d_b
            for j in range(4, 36):
                words[b + j] = rng.getrandbits(32)
    return words, stride_b, batch_stride_b


def main() -> int:
    rng = random.Random(20261222)
    M = 19  # Partial workgroup: 16 full + 3 partial rows
    n_tokens = 3
    experts_to_test = [0, 17, 127, 255]
    max_expert = max(experts_to_test) + 1
    weights, batch_stride_a = make_q3_weights(rng, max_expert, M)

    checked = 0
    for ne11 in (1, 8):
        activations, stride_b, batch_stride_b = make_activations(rng, n_tokens, ne11)
        stride_d = M
        batch_stride_d = 8 * stride_d
        row_ids_offset = 1 + 2 * 1

        p = {
            "M": M,
            "N": 8,
            "K": K,
            "stride_a": K,
            "stride_b": stride_b,
            "stride_d": stride_d,
            "batch_stride_a": batch_stride_a,
            "batch_stride_b": batch_stride_b,
            "batch_stride_d": batch_stride_d,
            "nei0": 8,
            "nei1": n_tokens,
            "nbi1": 8,
            "ne11": ne11,
            "n_as": max_expert,
            "row_ids_offset": row_ids_offset,
        }

        for expert in experts_to_test:
            for slot in range(8):
                tok = (slot + expert) % n_tokens
                packed = (tok << 16) | slot
                row_map = [1, expert, 1] + [packed] + [0] * (MAX_BN - 1)
                ref = run_original_tile(weights, activations, row_map, p, 0, M)
                got = run_singleton_tile(weights, activations, row_map, p, 0, M)
                assert ref.keys() == got.keys(), f"key mismatch ne11={ne11} exp={expert} slot={slot}"
                for k_idx, rv in ref.items():
                    gv = got[k_idx]
                    rb = struct.pack("<f", rv)
                    gb = struct.pack("<f", gv)
                    assert rb == gb, (
                        f"mismatch ne11={ne11} exp={expert} slot={slot} tok={tok} dst={k_idx}: "
                        f"ref={rv!r} got={gv!r}"
                    )
                checked += len(ref)

    print(f"OK: {checked} outputs bit-exact (ne11 in {{1,8}}, slots 0..7, experts {experts_to_test}, M={M}, K={K})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
