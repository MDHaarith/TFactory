#!/usr/bin/env python3
"""Convert a trained DFlash2 safetensors checkpoint (5L/3L, BF16/F16/F32) to an Iris-Xe-native GGUF.

Uses native libggml-base.so (quantize_row_q4_K_ref, quantize_row_q8_0_ref, quantize_row_q2_K_ref)
and clones tokenizer metadata + frozen Q4_K 32K head + I32 d2t from our calibrated base GGUF.
100% Python stdlib + ctypes (zero numpy/torch/safetensors deps).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import struct
from pathlib import Path

GGUF_ALIGN = 32
TYPE_F32 = 0
TYPE_Q8_0 = 8
TYPE_Q2_K = 10
TYPE_Q4_K = 12
TYPE_I32 = 26


def read_str(f) -> bytes:
    return f.read(struct.unpack("<Q", f.read(8))[0])


def write_str(f, s: str | bytes) -> None:
    b = s.encode("utf-8") if isinstance(s, str) else s
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def read_raw_val(f, t: int) -> bytes:
    if t in (0, 1, 7):
        return f.read(1)
    if t in (2, 3):
        return f.read(2)
    if t in (4, 5, 6):
        return f.read(4)
    if t in (10, 11, 12):
        return f.read(8)
    if t == 8:
        nb = f.read(8)
        return nb + f.read(struct.unpack("<Q", nb)[0])
    if t == 9:
        hdr = f.read(12)
        st, cnt = struct.unpack("<IQ", hdr)
        return b"".join([hdr] + [read_raw_val(f, st) for _ in range(cnt)])
    raise ValueError(f"unsupported GGUF kv type {t}")


def parse_gguf(path: Path):
    BLK = {
        0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
        8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
        13: (256, 176), 14: (256, 210), 15: (256, 292), 24: (1, 1), 25: (1, 2),
        26: (1, 4), 27: (1, 8), 28: (1, 8), 30: (1, 2),
    }
    f = open(path, "rb")
    magic, ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
    assert magic == b"GGUF", f"not GGUF: {path}"
    kvs = []
    for _ in range(nkv):
        k = read_str(f)
        t = struct.unpack("<I", f.read(4))[0]
        kvs.append((k, t, read_raw_val(f, t)))
    tensors = {}
    for _ in range(nt):
        name = read_str(f).decode("utf-8")
        nd = struct.unpack("<I", f.read(4))[0]
        dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
        tt, off = struct.unpack("<IQ", f.read(12))
        nel = 1
        for d in dims:
            nel *= d
        bs, bsz = BLK[tt]
        tensors[name] = (dims, tt, off, (nel // bs) * bsz)
    ds = (f.tell() + GGUF_ALIGN - 1) & ~(GGUF_ALIGN - 1)
    return f, ver, kvs, tensors, ds


def align_pad(f) -> None:
    rem = f.tell() % GGUF_ALIGN
    if rem:
        f.write(b"\x00" * (GGUF_ALIGN - rem))


def open_safetensors(path: Path):
    f = open(path, "rb")
    hdr_len = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    data_off = 8 + hdr_len
    return f, hdr, data_off


def read_st_f32_bytes(f, hdr, data_off: int, key: str) -> tuple[tuple[int, ...], bytes]:
    meta = hdr[key]
    dt = meta["dtype"]
    shape = tuple(int(x) for x in meta["shape"])
    s, e = meta["data_offsets"]
    f.seek(data_off + s)
    raw = f.read(e - s)
    if dt == "F32":
        return shape, raw
    if dt == "BF16":
        # Expand little-endian uint16 BF16 -> uint32 F32 by inserting 0x0000 low bytes.
        n = len(raw) // 2
        out = bytearray(n * 4)
        out[2::4] = raw[0::2]
        out[3::4] = raw[1::2]
        return shape, bytes(out)
    if dt == "F16":
        n = len(raw) // 2
        vals = struct.unpack(f"<{n}e", raw)
        return shape, struct.pack(f"<{n}f", *vals)
    raise ValueError(f"unsupported dtype {dt} for {key}")


def quantize_matrix(f32_bytes: bytes, shape: tuple[int, ...], qtype: int, lib) -> bytes:
    M, K = shape
    if qtype == TYPE_Q4_K:
        assert K % 256 == 0
        rb = (K // 256) * 144
        fn = lib.quantize_row_q4_K_ref
    elif qtype == TYPE_Q2_K:
        assert K % 256 == 0
        rb = (K // 256) * 84
        fn = lib.quantize_row_q2_K_ref
    elif qtype == TYPE_Q8_0:
        assert K % 32 == 0
        rb = (K // 32) * 34
        fn = lib.quantize_row_q8_0_ref
    else:
        raise ValueError(qtype)
    src_buf = (ctypes.c_char * len(f32_bytes)).from_buffer_copy(f32_bytes)
    out = bytearray(M * rb)
    out_buf = (ctypes.c_char * (M * rb)).from_buffer(out)
    base_src = ctypes.addressof(src_buf)
    base_dst = ctypes.addressof(out_buf)
    row_src = K * 4
    for r in range(M):
        fn(ctypes.c_void_p(base_src + r * row_src), ctypes.c_void_p(base_dst + r * rb), K)
    return bytes(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--safetensors", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--base-gguf", type=Path,
                    default=Path.home() / "models/dflash2-qwen4/dflash2-qwen4-q4k-all-calib32k-i32.gguf")
    ap.add_argument("--d2t-json", type=Path, default=None, help="verify d2t matches base GGUF exactly")
    ap.add_argument("--ffn-q2k", action="store_true", help="quantize ffn_{gate,up,down} to Q2_K instead of Q4_K")
    ap.add_argument("--causal", type=int, default=1, choices=[0, 1], help="dflash.attention.causal flag")
    ap.add_argument("--name", default="Dflash2 Qwen4 T4-QAT")
    ap.add_argument("--lib", type=Path,
                    default=Path.home() / ".cache/q4xe/slingshot_llama/build/bin/libggml-base.so")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    lib = ctypes.CDLL(str(args.lib))
    for fn in ("quantize_row_q4_K_ref", "quantize_row_q2_K_ref", "quantize_row_q8_0_ref"):
        getattr(lib, fn).argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]

    cfg = json.loads(args.config.read_text())
    n_layers = int(cfg["num_hidden_layers"])
    sf, shdr, sdoff = open_safetensors(args.safetensors)
    bf, ver, base_kvs, base_ts, bds = parse_gguf(args.base_gguf)

    # Verify d2t matches base GGUF if provided (output.weight rows are copied from base GGUF!)
    dims_d, tt_d, off_d, nb_d = base_ts["d2t"]
    bf.seek(bds + off_d)
    base_d2t_bytes = bf.read(nb_d)
    if args.d2t_json is not None:
        d2t_ids = json.loads(args.d2t_json.read_text())
        assert base_d2t_bytes == struct.pack(f"<{len(d2t_ids)}i", *d2t_ids), "d2t_32k.json does not match base-gguf d2t!"

    new_kvs = []
    for kb, t, vb in base_kvs:
        k = kb.decode("utf-8")
        if k == "general.name":
            nb = args.name.encode("utf-8")
            vb = struct.pack("<Q", len(nb)) + nb
        elif k == "dflash.block_count":
            vb = struct.pack("<I", n_layers)
        elif k == "dflash.attention.sliding_window_pattern":
            vb = struct.pack("<IQ", 7, n_layers) + (b"\x01" * n_layers)
        elif k == "dflash.attention.causal":
            vb = struct.pack("<B", args.causal)
        new_kvs.append((kb, t, vb))

    ffn_qt = TYPE_Q2_K if args.ffn_q2k else TYPE_Q4_K
    entries: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def add_q(gname: str, sname: str, qt: int):
        shape, f32b = read_st_f32_bytes(sf, shdr, sdoff, sname)
        M, K = shape
        entries.append((gname, (K, M), qt, quantize_matrix(f32b, shape, qt, lib)))

    def add_f32(gname: str, sname: str, dims_override: tuple[int, ...] | None = None):
        shape, f32b = read_st_f32_bytes(sf, shdr, sdoff, sname)
        dims = dims_override if dims_override is not None else tuple(reversed(shape))
        entries.append((gname, dims, TYPE_F32, f32b))

    add_q("selector_hidden.weight", "candidate_selector.hidden_projection.weight", TYPE_Q8_0)
    add_q("selector_predecessor.weight", "candidate_selector.predecessor_codebook", TYPE_Q8_0)
    add_q("selector_successor.weight", "candidate_selector.successor_codebook", TYPE_Q8_0)
    add_q("fc.weight", "fc.weight", TYPE_Q4_K)
    add_f32("enc.output_norm.weight", "hidden_norm.weight")

    for i in range(n_layers):
        p = f"layers.{i}"
        add_f32(f"blk.{i}.attn_conv_base", f"{p}.attention_conv.base_kernel", (2048, 2, 2))
        add_q(f"blk.{i}.attn_conv_proj.weight", f"{p}.attention_conv.kernel_projection.weight", TYPE_Q8_0)
        add_f32(f"blk.{i}.attn_norm.weight", f"{p}.input_layernorm.weight")
        add_q(f"blk.{i}.ffn_down.weight", f"{p}.mlp.down_proj.weight", ffn_qt)
        add_q(f"blk.{i}.ffn_gate.weight", f"{p}.mlp.gate_proj.weight", ffn_qt)
        add_q(f"blk.{i}.ffn_up.weight", f"{p}.mlp.up_proj.weight", ffn_qt)
        add_f32(f"blk.{i}.ffn_conv_base", f"{p}.mlp_conv.base_kernel", (2048, 2, 2))
        add_q(f"blk.{i}.ffn_conv_proj.weight", f"{p}.mlp_conv.kernel_projection.weight", TYPE_Q8_0)
        add_f32(f"blk.{i}.ffn_norm.weight", f"{p}.post_attention_layernorm.weight")
        add_f32(f"blk.{i}.attn_k_norm.weight", f"{p}.self_attn.k_norm.weight")
        add_q(f"blk.{i}.attn_k.weight", f"{p}.self_attn.k_proj.weight", TYPE_Q8_0)
        add_q(f"blk.{i}.attn_output.weight", f"{p}.self_attn.o_proj.weight", TYPE_Q4_K)
        add_f32(f"blk.{i}.attn_q_norm.weight", f"{p}.self_attn.q_norm.weight")
        add_q(f"blk.{i}.attn_q.weight", f"{p}.self_attn.q_proj.weight", TYPE_Q4_K)
        add_q(f"blk.{i}.attn_v.weight", f"{p}.self_attn.v_proj.weight", TYPE_Q8_0)

    add_f32("output_norm.weight", "norm.weight")
    entries.append(("d2t", dims_d, tt_d, base_d2t_bytes))

    dims_o, tt_o, off_o, nb_o = base_ts["output.weight"]
    bf.seek(bds + off_o)
    entries.append(("output.weight", dims_o, tt_o, bf.read(nb_o)))
    sf.close()
    bf.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    cur_off = 0
    offs = []
    for _, _, _, raw in entries:
        offs.append(cur_off)
        cur_off = (cur_off + len(raw) + GGUF_ALIGN - 1) & ~(GGUF_ALIGN - 1)

    with open(tmp, "wb") as wf:
        wf.write(struct.pack("<4sIQQ", b"GGUF", ver, len(entries), len(new_kvs)))
        for kb, t, vb in new_kvs:
            write_str(wf, kb)
            wf.write(struct.pack("<I", t))
            wf.write(vb)
        for (name, dims, tt, _), rel in zip(entries, offs):
            write_str(wf, name)
            wf.write(struct.pack("<I", len(dims)))
            wf.write(struct.pack(f"<{len(dims)}Q", *dims))
            wf.write(struct.pack("<IQ", tt, rel))
        align_pad(wf)
        base_pos = wf.tell()
        for (name, _, _, raw), rel in zip(entries, offs):
            assert wf.tell() - base_pos == rel, f"alignment drift at {name}"
            wf.write(raw)
            align_pad(wf)

    tmp.replace(args.out)
    print(f"WROTE {args.out} ({args.out.stat().st_size / 1e6:.2f} MB, layers={n_layers}, ffn_qt={ffn_qt}, causal={args.causal})")


if __name__ == "__main__":
    main()
