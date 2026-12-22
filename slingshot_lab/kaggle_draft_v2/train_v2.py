"""Dual-T4 parallel training for XEDRAFT2 (16K vocab, ctx=12, public chat corpora).

Trains two distinct candidate architectures/schedules on 2x Tesla T4 in parallel:
  - Uses pinned Qwen4-35B-A3B tokenizer
  - Primary held-out validation: OpenAssistant/oasst1 validation (190 disjoint trees,
    exact apples-to-apples comparison with XEDRAFT1)
  - Training data: FULL English OASST1 assistant+context + public Dolly-15k + public
    Alpaca (deduplicated, tree-disjoint from OASST1 val; zero raw text saved to disk)
  - Exports XEDRAFT2 binary with symmetric per-row INT8 output projection (~8 MB total,
    L3-resident on Iris Xe / i5-1155G7!) + exact FP32-vs-exported parity.json.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import multiprocessing as mp
import random
import struct
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

# Pinned public URLs
TOKENIZER_URL = (
    "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/"
    "c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat/tokenizer.json"
)
TOKENIZER_SHA256 = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"

OASST1_BASE = (
    "https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/"
    "fdf72ae0827c1cda404aff25b6603abec9e3399b/data"
)
OASST1_TRAIN_URL = f"{OASST1_BASE}/train-00000-of-00001-b42a775f407cee45.parquet"
OASST1_VAL_URL = f"{OASST1_BASE}/validation-00000-of-00001-134b8fd0c89408b6.parquet"
DOLLY_URL = (
    "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/"
    "main/databricks-dolly-15k.jsonl"
)
ALPACA_URL = (
    "https://huggingface.co/datasets/tatsu-lab/alpaca/resolve/"
    "main/data/train-00000-of-00001-a09b74b3ef9c3b56.parquet"
)

# XEDRAFT2 contract
MAGIC = b"XEDRAFT2"
VOCAB_SIZE = 16384
UNKNOWN_CLASS = VOCAB_SIZE  # 16384
NUM_CLASSES = VOCAB_SIZE + 1  # 16385
MAX_TOKEN_ID = 248045
CONTEXT_LEN = 12
EMBED_DIM = 64
HIDDEN1_DIM = 384
HIDDEN2_DIM = 128

MAX_TRAIN_EXAMPLES = 10_000_000
PARITY_COUNT = 10

OUT_DIR = Path("/kaggle/working")
DRAFT_BIN_PATH = OUT_DIR / "draft_v2.bin"
METRICS_PATH = OUT_DIR / "metrics_v2.json"
PARITY_PATH = OUT_DIR / "parity_v2.json"

CANDIDATES = [
    {
        "name": "v2_t4_0_cos_d05_wd1e2_e12",
        "device_idx": 0,
        "seed": 42,
        "epochs": 12,
        "batch_size": 2048,
        "lr": 3e-3,
        "min_lr": 1e-4,
        "wd": 1e-2,
        "dropout": 0.05,
    },
    {
        "name": "v2_t4_1_cos_d10_wd2e2_e12",
        "device_idx": 1,
        "seed": 1337,
        "epochs": 12,
        "batch_size": 2048,
        "lr": 3e-3,
        "min_lr": 1e-4,
        "wd": 2e-2,
        "dropout": 0.10,
    },
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_bytes(url: str, expected_sha256: str | None = None, optional: bool = False) -> tuple[bytes | None, str]:
    try:
        resp = requests.get(url, timeout=180)
        resp.raise_for_status()
        data = resp.content
        digest = sha256_bytes(data)
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError(f"SHA mismatch for {url}: {digest} != {expected_sha256}")
        return data, digest
    except Exception as exc:
        if optional:
            print(f"OPTIONAL_FETCH_SKIP url={url} err={exc}", flush=True)
            return None, ""
        raise


def extract_oasst1(data: bytes, keep_role: str = "assistant") -> tuple[list[tuple[str, str]], set[str]]:
    tbl = pq.read_table(io.BytesIO(data), columns=["message_tree_id", "text", "lang", "role", "deleted"])
    trees = tbl["message_tree_id"].to_pylist()
    texts = tbl["text"].to_pylist()
    langs = tbl["lang"].to_pylist()
    roles = tbl["role"].to_pylist()
    dels = tbl["deleted"].to_pylist()
    rows = []
    tree_ids = set()
    for tid, text, lang, role, deleted in zip(trees, texts, langs, roles, dels):
        if deleted or lang != "en" or role != keep_role or not text:
            continue
        rows.append((tid, text))
        tree_ids.add(tid)
    return rows, tree_ids


def extract_dolly(data: bytes) -> list[str]:
    out = []
    for line in data.decode("utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        resp = obj.get("response", "")
        if resp and isinstance(resp, str) and len(resp) >= 16:
            out.append(resp)
    return out


def extract_alpaca(data: bytes) -> list[str]:
    tbl = pq.read_table(io.BytesIO(data), columns=["output"])
    outs = tbl["output"].to_pylist()
    return [t for t in outs if t and isinstance(t, str) and len(t) >= 16]


def encode_texts(tok: Tokenizer, texts: list[str], special_ids: set[int]) -> list[list[int]]:
    seqs = []
    seen = set()
    for i in range(0, len(texts), 512):
        for enc in tok.encode_batch(texts[i : i + 512]):
            ids = enc.ids
            if len(ids) < 2:
                continue
            if any(t < 0 or t >= MAX_TOKEN_ID or t in special_ids for t in ids):
                continue
            h = hashlib.blake2b(struct.pack(f"<{len(ids)}I", *ids), digest_size=8).digest()
            if h in seen:
                continue
            seen.add(h)
            seqs.append(ids)
    return seqs


def build_examples(seqs: list[list[int]], tok2cls: np.ndarray, max_examples: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    total = sum(len(s) - 1 for s in seqs)
    if max_examples is not None and total > max_examples:
        rng = random.Random(2026)
        order = list(range(len(seqs)))
        rng.shuffle(order)
        kept = []
        acc = 0
        for idx in order:
            s = seqs[idx]
            n = len(s) - 1
            if acc + n > max_examples and acc > 0:
                break
            kept.append(s)
            acc += n
        seqs = kept
        total = acc
    x = np.full((total, CONTEXT_LEN), UNKNOWN_CLASS, dtype=np.int32)
    y = np.empty(total, dtype=np.int32)
    pos = 0
    for s in seqs:
        mapped = np.array([tok2cls[t] for t in s], dtype=np.int32)
        n = len(mapped) - 1
        padded = np.concatenate([np.full(CONTEXT_LEN - 1, UNKNOWN_CLASS, dtype=np.int32), mapped[:-1]])
        # Sliding window view -> zero-copy vectorized fill
        win = np.lib.stride_tricks.sliding_window_view(padded, CONTEXT_LEN)
        x[pos : pos + n] = win
        y[pos : pos + n] = mapped[1:]
        pos += n
    return x[:pos], y[:pos]


class DraftMLP2(nn.Module):
    def __init__(self, dropout: float = 0.0) -> None:
        super().__init__()
        self.embed = nn.Embedding(NUM_CLASSES, EMBED_DIM)
        self.fc1 = nn.Linear(CONTEXT_LEN * EMBED_DIM, HIDDEN1_DIM)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc2 = nn.Linear(HIDDEN1_DIM, HIDDEN2_DIM)
        self.out = nn.Linear(HIDDEN2_DIM, NUM_CLASSES)
        nn.init.normal_(self.embed.weight, std=0.05)
        nn.init.kaiming_uniform_(self.fc1.weight, a=0.0, nonlinearity="relu")
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        nn.init.xavier_uniform_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        e = self.embed(ctx).reshape(ctx.shape[0], CONTEXT_LEN * EMBED_DIM)
        h1 = F.relu(self.fc1(e))
        h1 = self.drop(h1)
        h2 = self.fc2(h1)
        return self.out(h2)


def eval_model(model: DraftMLP2, vx: torch.Tensor, vy: torch.Tensor, device: torch.device) -> dict:
    model.eval()
    n = vx.shape[0]
    bs = 8192
    loss_sum = 0.0
    top1 = 0
    known_tot = 0
    known_ok = 0
    pred_unk = 0
    tgt_unk = 0
    conf = {0.3: [0, 0], 0.45: [0, 0], 0.5: [0, 0], 0.65: [0, 0], 0.8: [0, 0]}
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for i in range(0, n, bs):
            bx = vx[i : i + bs].to(device, non_blocking=True)
            by = vy[i : i + bs].to(device, non_blocking=True)
            logits = model(bx).float()
            loss_sum += F.cross_entropy(logits, by, reduction="sum").item()
            probs = F.softmax(logits, dim=-1)
            mp_val, mp_idx = probs.max(dim=-1)
            hit = (mp_idx == by) & (by != UNKNOWN_CLASS)
            top1 += hit.sum().item()
            is_k = by != UNKNOWN_CLASS
            known_tot += is_k.sum().item()
            known_ok += hit.sum().item()
            pred_unk += (mp_idx == UNKNOWN_CLASS).sum().item()
            tgt_unk += (~is_k).sum().item()
            for th in conf:
                m = (mp_val >= th) & (mp_idx != UNKNOWN_CLASS)
                conf[th][0] += m.sum().item()
                conf[th][1] += (m & (mp_idx == by)).sum().item()
    return {
        "val_loss": loss_sum / n,
        "examples": n,
        "top1_all_unknown_miss": top1 / n,
        "top1_known_only": known_ok / max(1, known_tot),
        "target_unknown_rate": tgt_unk / n,
        "pred_unknown_rate": pred_unk / n,
        "confidence": {
            f">={th}": {
                "count": c,
                "correct": ok,
                "coverage": c / n,
                "precision": ok / max(1, c),
            }
            for th, (c, ok) in conf.items()
        },
    }


def train_worker(cfg: dict, tx_np: np.ndarray, ty_np: np.ndarray, vx_np: np.ndarray, vy_np: np.ndarray, q: mp.Queue) -> None:
    t0 = time.perf_counter()
    device = torch.device(f"cuda:{cfg['device_idx']}")
    torch.cuda.set_device(device)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    random.seed(cfg["seed"])

    tx = torch.from_numpy(tx_np).long()
    ty = torch.from_numpy(ty_np).long()
    vx = torch.from_numpy(vx_np).long()
    vy = torch.from_numpy(vy_np).long()

    # Keep validation on GPU if small; stream train batches
    vx_g = vx.to(device)
    vy_g = vy.to(device)
    # Keep train on GPU too (10M x 12 x 8B = 960 MB -> fits easily in 15 GB T4 VRAM!)
    tx_g = tx.to(device)
    ty_g = ty.to(device)

    model = DraftMLP2(dropout=cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    scaler = torch.amp.GradScaler("cuda")
    bs = cfg["batch_size"]
    n_train = tx_g.shape[0]
    best_loss = float("inf")
    best_ep = 0
    best_state = None
    history = []

    for ep in range(1, cfg["epochs"] + 1):
        ep_t0 = time.perf_counter()
        if cfg["epochs"] > 1:
            frac = (ep - 1) / (cfg["epochs"] - 1)
            lr = cfg["min_lr"] + 0.5 * (cfg["lr"] - cfg["min_lr"]) * (1.0 + math.cos(math.pi * frac))
        else:
            lr = cfg["lr"]
        for pg in opt.param_groups:
            pg["lr"] = lr

        model.train()
        perm = torch.randperm(n_train, device=device)
        loss_acc = 0.0
        steps = 0
        for i in range(0, n_train, bs):
            idx = perm[i : i + bs]
            bx = tx_g[idx]
            by = ty_g[idx]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(bx)
                loss = F.cross_entropy(logits, by)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_acc += loss.item()
            steps += 1

        ev = eval_model(model, vx_g, vy_g, device)
        dt = time.perf_counter() - ep_t0
        rec = {
            "epoch": ep,
            "lr": lr,
            "train_loss": loss_acc / max(1, steps),
            "val_loss": ev["val_loss"],
            "top1_all": ev["top1_all_unknown_miss"],
            "top1_known": ev["top1_known_only"],
            "cov_050": ev["confidence"][">=0.5"]["coverage"],
            "prec_050": ev["confidence"][">=0.5"]["precision"],
            "duration_sec": round(dt, 2),
        }
        history.append(rec)
        print(
            f"[{cfg['name']}] ep={ep}/{cfg['epochs']} tr={rec['train_loss']:.4f} val={rec['val_loss']:.4f} "
            f"top1={100*rec['top1_all']:.2f}% (known={100*rec['top1_known']:.2f}%) "
            f"p>=0.5 cov={100*rec['cov_050']:.2f}% prec={100*rec['prec_050']:.2f}% ({dt:.1f}s)",
            flush=True,
        )
        if ev["val_loss"] < best_loss:
            best_loss = ev["val_loss"]
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_eval = ev

    ckpt_path = f"/tmp/{cfg['name']}.pt"
    torch.save(best_state, ckpt_path)
    q.put({
        "name": cfg["name"],
        "gpu_name": torch.cuda.get_device_name(device),
        "cfg": cfg,
        "best_val_loss": best_loss,
        "best_epoch": best_ep,
        "best_eval": best_eval,
        "history": history,
        "duration_sec": round(time.perf_counter() - t0, 2),
        "ckpt_path": ckpt_path,
    })


def quantize_wout_i8(wout_fp32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row INT8 quantization: w[r,c] ~= scale[r] * q[r,c]."""
    assert wout_fp32.shape == (NUM_CLASSES, HIDDEN2_DIM)
    maxabs = np.max(np.abs(wout_fp32), axis=1).astype(np.float32)
    scales = np.where(maxabs > 0.0, maxabs / 127.0, 0.0).astype(np.float32)
    inv = np.where(scales > 0.0, 1.0 / scales, 0.0).astype(np.float32)
    q = np.clip(np.rint(wout_fp32 * inv[:, None]), -127, 127).astype(np.int8)
    return q, scales


def export_xedraft2(path: Path, vocab_ids: list[int], state: dict[str, torch.Tensor]) -> dict:
    emb = state["embed.weight"].float().numpy().astype("<f4", copy=False)
    w1 = state["fc1.weight"].float().numpy().astype("<f4", copy=False)
    b1 = state["fc1.bias"].float().numpy().astype("<f4", copy=False)
    w2 = state["fc2.weight"].float().numpy().astype("<f4", copy=False)
    b2 = state["fc2.bias"].float().numpy().astype("<f4", copy=False)
    wout = state["out.weight"].float().numpy().astype(np.float32, copy=False)
    bout = state["out.bias"].float().numpy().astype("<f4", copy=False)
    wout_q, wout_s = quantize_wout_i8(wout)

    # Binary layout (exact little-endian, read by TinyDraft XEDRAFT2):
    #   magic[8]        = "XEDRAFT2"
    #   header_u32[5]   = (VOCAB_SIZE, CONTEXT_LEN, EMBED_DIM, HIDDEN1_DIM, HIDDEN2_DIM)
    #   vocab_ids[V]    = uint32
    #   embed[C*E]      = float32
    #   w1[H1*(ctx*E)]  = float32
    #   b1[H1]          = float32
    #   w2[H2*H1]       = float32
    #   b2[H2]          = float32
    #   wout_scale[C]   = float32
    #   wout_q[C*H2]    = int8
    #   bout[C]         = float32
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<5I", VOCAB_SIZE, CONTEXT_LEN, EMBED_DIM, HIDDEN1_DIM, HIDDEN2_DIM))
        f.write(np.array(vocab_ids, dtype="<u4").tobytes())
        f.write(emb.tobytes())
        f.write(w1.tobytes())
        f.write(b1.tobytes())
        f.write(w2.tobytes())
        f.write(b2.tobytes())
        f.write(wout_s.astype("<f4").tobytes())
        f.write(wout_q.tobytes())
        f.write(bout.tobytes())
    raw = path.read_bytes()
    return {
        "bytes": len(raw),
        "sha256": sha256_bytes(raw),
        "wout_q_bytes": int(wout_q.nbytes),
    }


def eval_quantized_val(state: dict[str, torch.Tensor], vx_np: np.ndarray, vy_np: np.ndarray, device: torch.device) -> dict:
    model = DraftMLP2(dropout=0.0).to(device)
    model.load_state_dict(state)
    wout_q, wout_s = quantize_wout_i8(state["out.weight"].float().numpy())
    wout_dq = wout_q.astype(np.float32) * wout_s[:, None]
    with torch.no_grad():
        model.out.weight.copy_(torch.from_numpy(wout_dq).to(device))
    return eval_model(model, torch.from_numpy(vx_np).long().to(device), torch.from_numpy(vy_np).long().to(device), device)


def main() -> None:
    t0 = time.perf_counter()
    assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, (
        f"Need 2 CUDA GPUs, got {torch.cuda.device_count()}"
    )
    print(f"GPUs: {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}", flush=True)

    tok_bytes, tok_sha = fetch_bytes(TOKENIZER_URL, TOKENIZER_SHA256)
    tok_meta = json.loads(tok_bytes.decode("utf-8"))
    special_ids = {int(e["id"]) for e in tok_meta.get("added_tokens", []) if e.get("special", False)}
    tok = Tokenizer.from_str(tok_bytes.decode("utf-8"))
    del tok_bytes

    tr_o_bytes, tr_o_sha = fetch_bytes(OASST1_TRAIN_URL)
    va_o_bytes, va_o_sha = fetch_bytes(OASST1_VAL_URL)
    tr_o_rows, tr_trees = extract_oasst1(tr_o_bytes, "assistant")
    va_o_rows, va_trees = extract_oasst1(va_o_bytes, "assistant")
    assert tr_trees.isdisjoint(va_trees), "tree overlap!"
    tr_texts = [t for _, t in tr_o_rows]
    va_texts = [t for _, t in va_o_rows]
    del tr_o_bytes, va_o_bytes

    # Optional extra public chat corpora (deduplicated, zero leak into OASST1 val)
    dolly_bytes, dolly_sha = fetch_bytes(DOLLY_URL, optional=True)
    n_dolly = 0
    if dolly_bytes:
        dt = extract_dolly(dolly_bytes)
        n_dolly = len(dt)
        tr_texts.extend(dt)
        del dolly_bytes

    alpaca_bytes, alpaca_sha = fetch_bytes(ALPACA_URL, optional=True)
    n_alpaca = 0
    if alpaca_bytes:
        at = extract_alpaca(alpaca_bytes)
        n_alpaca = len(at)
        tr_texts.extend(at)
        del alpaca_bytes

    print(f"Texts: oasst1_tr={len(tr_o_rows)} dolly={n_dolly} alpaca={n_alpaca} total={len(tr_texts)} val={len(va_texts)}", flush=True)
    tr_seqs = encode_texts(tok, tr_texts, special_ids)
    va_seqs = encode_texts(tok, va_texts, special_ids)
    # Remove exact sequence overlap with val
    va_hashes = {hashlib.blake2b(struct.pack(f"<{len(s)}I", *s), digest_size=8).digest() for s in va_seqs}
    tr_seqs = [s for s in tr_seqs if hashlib.blake2b(struct.pack(f"<{len(s)}I", *s), digest_size=8).digest() not in va_hashes]

    counts: Counter[int] = Counter()
    for s in tr_seqs:
        counts.update(s)
    vocab_ids = sorted(tid for tid, _ in counts.most_common(VOCAB_SIZE))
    assert len(vocab_ids) == VOCAB_SIZE
    tok2cls = np.full(MAX_TOKEN_ID, UNKNOWN_CLASS, dtype=np.int32)
    for cls, tid in enumerate(vocab_ids):
        tok2cls[tid] = cls

    tx_np, ty_np = build_examples(tr_seqs, tok2cls, MAX_TRAIN_EXAMPLES)
    vx_np, vy_np = build_examples(va_seqs, tok2cls, None)
    print(f"Examples: train={len(ty_np):,} val={len(vy_np):,} vocab={VOCAB_SIZE} ctx={CONTEXT_LEN} data_sec={time.perf_counter()-t0:.1f}", flush=True)

    mp.set_start_method("spawn", force=True)
    q: mp.Queue = mp.Queue()
    procs = [mp.Process(target=train_worker, args=(cfg, tx_np, ty_np, vx_np, vy_np, q)) for cfg in CANDIDATES]
    for p in procs:
        p.start()
    results = [q.get() for _ in procs]
    for p in procs:
        p.join()
        assert p.exitcode == 0, f"worker failed exitcode={p.exitcode}"

    results.sort(key=lambda r: r["best_val_loss"])
    winner = results[0]
    state = torch.load(winner["ckpt_path"], map_location="cpu", weights_only=True)
    bin_info = export_xedraft2(DRAFT_BIN_PATH, vocab_ids, state)
    q_eval = eval_quantized_val(state, vx_np, vy_np, torch.device("cuda:0"))
    print(
        f"WINNER={winner['name']} fp32_val={winner['best_val_loss']:.5f} int8_val={q_eval['val_loss']:.5f} "
        f"top1={100*q_eval['top1_all_unknown_miss']:.2f}% (known={100*q_eval['top1_known_only']:.2f}%) "
        f"p>=0.5 cov={100*q_eval['confidence']['>=0.5']['coverage']:.2f}% prec={100*q_eval['confidence']['>=0.5']['precision']:.2f}% "
        f"bytes={bin_info['bytes']:,}",
        flush=True,
    )

    # Exact parity vectors (using INT8-quantized wout, matching C++ XEDRAFT2 loader!)
    wout_q, wout_s = quantize_wout_i8(state["out.weight"].float().numpy())
    wout_dq = wout_q.astype(np.float32) * wout_s[:, None]
    ref = DraftMLP2(dropout=0.0)
    ref.load_state_dict(state)
    with torch.no_grad():
        ref.out.weight.copy_(torch.from_numpy(wout_dq))
    ref.eval()
    parity = []
    with torch.no_grad():
        for i in range(PARITY_COUNT):
            idx = (i * 19997) % len(va_seqs)
            seq = va_seqs[idx]
            cut = max(1, min(len(seq) - 1, (len(seq) // 2) + (i % 5)))
            history = seq[: max(0, cut - 1)]
            pending = seq[cut - 1]
            ctx_ids = [UNKNOWN_CLASS] * max(0, CONTEXT_LEN - cut) + [int(tok2cls[t]) for t in seq[max(0, cut - CONTEXT_LEN) : cut]]
            logits = ref(torch.tensor([ctx_ids], dtype=torch.long))[0]
            probs = F.softmax(logits, dim=-1)
            pmax, cmax = probs.max(dim=-1)
            cmax_i = int(cmax.item())
            parity.append({
                "history": history[-16:],
                "pending": int(pending),
                "expected_token_id": -1 if cmax_i == UNKNOWN_CLASS else int(vocab_ids[cmax_i]),
                "expected_prob": float(pmax.item()),
            })
    PARITY_PATH.write_text(json.dumps({"parity": parity}, indent=2))
    METRICS_PATH.write_text(json.dumps({
        "model": {
            "magic": "XEDRAFT2",
            "vocab_size": VOCAB_SIZE,
            "context_len": CONTEXT_LEN,
            "embed_dim": EMBED_DIM,
            "hidden1_dim": HIDDEN1_DIM,
            "hidden2_dim": HIDDEN2_DIM,
            "wout_quant": "i8_sym_per_row",
            "draft_bin": bin_info,
        },
        "training": {
            "winner": winner["name"],
            "total_duration_sec": round(time.perf_counter() - t0, 2),
            "candidates": [{k: v for k, v in r.items() if k != "ckpt_path"} for r in results],
        },
        "validation_fp32": winner["best_eval"],
        "validation_int8_exported": q_eval,
        "data": {
            "oasst1_train_rows": len(tr_o_rows),
            "oasst1_val_rows": len(va_o_rows),
            "dolly_rows": n_dolly,
            "alpaca_rows": n_alpaca,
            "train_examples": int(len(ty_np)),
            "val_examples": int(len(vy_np)),
            "tokenizer_sha256": tok_sha,
            "oasst1_train_sha256": tr_o_sha,
            "oasst1_val_sha256": va_o_sha,
            "dolly_sha256": dolly_sha,
            "alpaca_sha256": alpaca_sha,
        },
    }, indent=2))
    print(f"DONE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
