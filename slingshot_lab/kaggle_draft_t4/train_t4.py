"""Dual-T4 parallel training script for the Slingshot Qwen4 chat draft (XEDRAFT1).

Verifies two Tesla T4 GPUs, fetches the pinned Qwen4-35B-A3B tokenizer and
OpenAssistant/oasst1 parquet splits into memory, trains two distinct candidate
DraftLM configs in parallel (one per T4 GPU), selects the lowest validation loss
checkpoint, and writes:
  - /kaggle/working/draft.bin   (exact little-endian XEDRAFT1 binary)
  - /kaggle/working/metrics.json
  - /kaggle/working/parity.json

No raw dataset files or message text are saved to disk.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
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

# ---------------------------------------------------------------------------
# Pinned inputs and XEDRAFT1 contract constants (must match tiny_draft.hpp)
# ---------------------------------------------------------------------------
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

MAGIC = b"XEDRAFT1"
VOCAB_SIZE = 4096
UNKNOWN_CLASS = VOCAB_SIZE  # 4096
NUM_CLASSES = VOCAB_SIZE + 1  # 4097
MAX_TOKEN_ID = 248045  # strict upper bound: valid target IDs are < 248045
CONTEXT_LEN = 8

EMBED_DIM = 48
HIDDEN1_DIM = 256
HIDDEN2_DIM = 64

MAX_TRAIN_EXAMPLES = 2_400_000
REQUEST_TIMEOUT_SEC = 180
PARITY_COUNT = 10

OUT_DIR = Path("/kaggle/working")
DRAFT_BIN_PATH = OUT_DIR / "draft.bin"
METRICS_PATH = OUT_DIR / "metrics.json"
PARITY_PATH = OUT_DIR / "parity.json"

CANDIDATES = [
    {
        "name": "t4_0_cos_bs2048_lr3e3",
        "device_idx": 0,
        "seed": 42,
        "epochs": 16,
        "batch_size": 2048,
        "learning_rate": 3e-3,
        "min_lr": 3e-4,
        "weight_decay": 1e-2,
        "label_smoothing": 0.0,
    },
    {
        "name": "t4_1_cos_bs1024_lr2e3",
        "device_idx": 1,
        "seed": 1337,
        "epochs": 16,
        "batch_size": 1024,
        "learning_rate": 2e-3,
        "min_lr": 2e-4,
        "weight_decay": 5e-3,
        "label_smoothing": 0.0,
    },
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_bytes(url: str, expected_sha256: str | None = None) -> tuple[bytes, str]:
    resp = requests.get(url, timeout=REQUEST_TIMEOUT_SEC)
    resp.raise_for_status()
    data = resp.content
    digest = sha256_bytes(data)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(
            f"SHA256 mismatch for {url}: expected {expected_sha256}, got {digest}"
        )
    return data, digest


def load_tokenizer(tok_bytes: bytes) -> tuple[Tokenizer, set[int]]:
    tok_text = tok_bytes.decode("utf-8")
    tok_meta = json.loads(tok_text)
    special_ids: set[int] = set()
    for entry in tok_meta.get("added_tokens", []):
        if entry.get("special", False):
            tok_id = entry.get("id")
            if isinstance(tok_id, int):
                special_ids.add(tok_id)
    return Tokenizer.from_str(tok_text), special_ids


def extract_assistant_messages(
    parquet_bytes: bytes,
    tokenizer: Tokenizer,
    special_ids: set[int],
    disallowed_tree_ids: set[str] | None = None,
    seen_text_hashes: set[str] | None = None,
) -> tuple[list[list[int]], set[str], dict[str, int]]:
    table = pq.read_table(
        io.BytesIO(parquet_bytes),
        columns=["text", "lang", "role", "deleted", "message_tree_id"],
    )
    texts = table["text"].to_pylist()
    langs = table["lang"].to_pylist()
    roles = table["role"].to_pylist()
    deleted_flags = table["deleted"].to_pylist()
    tree_ids = table["message_tree_id"].to_pylist()

    if seen_text_hashes is None:
        seen_text_hashes = set()

    stats = {
        "rows_total": len(texts),
        "rows_non_en": 0,
        "rows_non_assistant": 0,
        "rows_deleted": 0,
        "rows_empty": 0,
        "rows_disjoint_dropped": 0,
        "rows_dedup_dropped": 0,
        "rows_special_or_oob_id_dropped": 0,
        "rows_too_short": 0,
        "messages_kept": 0,
        "tokens_kept": 0,
    }
    kept_messages: list[list[int]] = []
    kept_tree_ids: set[str] = set()

    for text, lang, role, deleted, tree_id in zip(
        texts, langs, roles, deleted_flags, tree_ids
    ):
        if lang != "en":
            stats["rows_non_en"] += 1
            continue
        if role != "assistant":
            stats["rows_non_assistant"] += 1
            continue
        if bool(deleted):
            stats["rows_deleted"] += 1
            continue
        if not isinstance(text, str):
            stats["rows_empty"] += 1
            continue
        stripped = text.strip()
        if not stripped:
            stats["rows_empty"] += 1
            continue
        if (
            disallowed_tree_ids is not None
            and isinstance(tree_id, str)
            and tree_id in disallowed_tree_ids
        ):
            stats["rows_disjoint_dropped"] += 1
            continue

        text_hash = hashlib.sha256(stripped.encode("utf-8")).hexdigest()
        if text_hash in seen_text_hashes:
            stats["rows_dedup_dropped"] += 1
            continue

        ids = tokenizer.encode(stripped, add_special_tokens=False).ids
        if any((tid < 0 or tid >= MAX_TOKEN_ID or tid in special_ids) for tid in ids):
            stats["rows_special_or_oob_id_dropped"] += 1
            continue

        seen_text_hashes.add(text_hash)
        if len(ids) < 2:
            stats["rows_too_short"] += 1
            continue

        kept_messages.append(ids)
        if isinstance(tree_id, str):
            kept_tree_ids.add(tree_id)
        stats["messages_kept"] += 1
        stats["tokens_kept"] += len(ids)

    return kept_messages, kept_tree_ids, stats


def build_vocab(train_messages: list[list[int]]) -> tuple[np.ndarray, dict[int, int]]:
    counts: Counter[int] = Counter()
    for msg in train_messages:
        counts.update(msg)
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    top = [tid for tid, _ in ordered[:VOCAB_SIZE]]
    if len(top) != VOCAB_SIZE:
        raise ValueError(f"Expected {VOCAB_SIZE} distinct vocab tokens, found {len(top)}")
    if any(tid < 0 or tid >= MAX_TOKEN_ID for tid in top):
        raise ValueError("Vocab contains token ID outside [0, 248045)")
    return np.asarray(top, dtype=np.uint32), {int(tid): idx for idx, tid in enumerate(top)}


def build_examples(
    messages: list[list[int]],
    id_to_class: dict[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    total = sum(len(msg) - 1 for msg in messages if len(msg) >= 2)
    x = np.full((total, CONTEXT_LEN), UNKNOWN_CLASS, dtype=np.int16)
    y = np.empty((total,), dtype=np.int16)
    write_idx = 0
    for msg in messages:
        if len(msg) < 2:
            continue
        mapped = np.fromiter(
            (id_to_class.get(tid, UNKNOWN_CLASS) for tid in msg),
            dtype=np.int16,
            count=len(msg),
        )
        n = len(mapped) - 1
        for k in range(1, CONTEXT_LEN + 1):
            if n >= k:
                x[write_idx + k - 1 : write_idx + n, CONTEXT_LEN - k] = mapped[0 : n - k + 1]
        y[write_idx : write_idx + n] = mapped[1:]
        write_idx += n
    if write_idx != total:
        raise RuntimeError(f"Example count mismatch: {write_idx} != {total}")
    return x, y


class DraftLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(NUM_CLASSES, EMBED_DIM)
        self.dense1 = nn.Linear(CONTEXT_LEN * EMBED_DIM, HIDDEN1_DIM)
        self.dense2 = nn.Linear(HIDDEN1_DIM, HIDDEN2_DIM)
        self.out = nn.Linear(HIDDEN2_DIM, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embedding(x).reshape(x.size(0), CONTEXT_LEN * EMBED_DIM)
        h = F.relu(self.dense1(h))
        h = self.dense2(h)
        return self.out(h)


@torch.no_grad()
def evaluate_device(
    model: DraftLM,
    x_val_t: torch.Tensor,
    y_val_t: torch.Tensor,
    batch_size: int = 8192,
) -> dict:
    model.eval()
    n = int(y_val_t.size(0))
    total_loss = 0.0
    correct_all = 0
    pred_unk = 0
    tgt_unk = int((y_val_t == UNKNOWN_CLASS).sum().item())
    known_total = int((y_val_t != UNKNOWN_CLASS).sum().item())
    known_correct = 0

    thresholds = (0.5, 0.8)
    cov_counts = {t: 0 for t in thresholds}
    cov_correct = {t: 0 for t in thresholds}

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        xb = x_val_t[start:end]
        yb = y_val_t[start:end]
        logits = model(xb)
        total_loss += float(F.cross_entropy(logits, yb, reduction="sum").item())
        probs = F.softmax(logits, dim=-1)
        max_probs, preds = torch.max(probs, dim=-1)

        is_pk = preds != UNKNOWN_CLASS
        is_tk = yb != UNKNOWN_CLASS
        is_m = preds == yb

        pred_unk += int((~is_pk).sum().item())
        correct_all += int((is_pk & is_m).sum().item())
        known_correct += int((is_tk & is_pk & is_m).sum().item())

        for t in thresholds:
            acc = is_pk & (max_probs >= t)
            cov_counts[t] += int(acc.sum().item())
            cov_correct[t] += int((acc & is_m).sum().item())

    confidence = {}
    for t in thresholds:
        c = cov_counts[t]
        h = cov_correct[t]
        confidence[f">={t:.1f}"] = {
            "count": c,
            "correct": h,
            "coverage": c / n if n else 0.0,
            "precision": h / c if c else 0.0,
        }

    return {
        "val_loss": total_loss / n if n else 0.0,
        "examples": n,
        "top1_all_unknown_miss": correct_all / n if n else 0.0,
        "top1_known_targets_only": known_correct / known_total if known_total else 0.0,
        "target_unknown_count": tgt_unk,
        "target_unknown_rate": tgt_unk / n if n else 0.0,
        "pred_unknown_count": pred_unk,
        "pred_unknown_rate": pred_unk / n if n else 0.0,
        "confidence": confidence,
    }


def export_draft_bin(model: DraftLM, vocab_ids: np.ndarray, path: Path) -> dict:
    arrays = [
        ("embedding", model.embedding.weight.detach().cpu().numpy(), (NUM_CLASSES, EMBED_DIM)),
        ("dense1.weight", model.dense1.weight.detach().cpu().numpy(), (HIDDEN1_DIM, CONTEXT_LEN * EMBED_DIM)),
        ("dense1.bias", model.dense1.bias.detach().cpu().numpy(), (HIDDEN1_DIM,)),
        ("dense2.weight", model.dense2.weight.detach().cpu().numpy(), (HIDDEN2_DIM, HIDDEN1_DIM)),
        ("dense2.bias", model.dense2.bias.detach().cpu().numpy(), (HIDDEN2_DIM,)),
        ("out.weight", model.out.weight.detach().cpu().numpy(), (NUM_CLASSES, HIDDEN2_DIM)),
        ("out.bias", model.out.bias.detach().cpu().numpy(), (NUM_CLASSES,)),
    ]
    buf = io.BytesIO()
    buf.write(MAGIC)
    buf.write(vocab_ids.astype("<u4", copy=False).tobytes(order="C"))
    expected_floats = 0
    for name, arr, shape in arrays:
        if arr.shape != shape:
            raise ValueError(f"Tensor {name} shape mismatch: {arr.shape} != {shape}")
        le = np.ascontiguousarray(arr, dtype="<f4")
        if not np.isfinite(le).all():
            raise ValueError(f"Tensor {name} contains non-finite values")
        buf.write(le.tobytes(order="C"))
        expected_floats += le.size
    payload = buf.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return {
        "bytes": len(payload),
        "float_count": expected_floats,
        "sha256": sha256_bytes(payload),
    }


@torch.no_grad()
def build_parity(
    model: DraftLM,
    vocab_ids: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    count: int = PARITY_COUNT,
) -> dict:
    model_cpu = model.cpu().eval()
    n = len(y_val)
    actual = min(count, n)
    indices = np.linspace(0, n - 1, num=actual, dtype=np.int64).tolist()
    vocab_list = vocab_ids.tolist()

    def c2t(cid: int) -> int:
        return -1 if cid == UNKNOWN_CLASS else int(vocab_list[cid])

    xb = torch.from_numpy(x_val[indices].astype(np.int64, copy=False))
    probs = F.softmax(model_cpu(xb), dim=-1).numpy().astype(np.float32)

    samples = []
    for row_i, val_idx in enumerate(indices):
        ctx_cls = [int(c) for c in x_val[val_idx].tolist()]
        tgt_cls = int(y_val[val_idx])
        p = probs[row_i]
        pred_cls = int(np.argmax(p))
        top5 = np.argsort(-p)[:5].tolist()
        samples.append(
            {
                "val_index": int(val_idx),
                "context_class_ids": ctx_cls,
                "context_token_ids": [c2t(c) for c in ctx_cls],
                "target_class_id": tgt_cls,
                "target_token_id": c2t(tgt_cls),
                "pred_class_id": pred_cls,
                "pred_token_id": c2t(pred_cls),
                "abstain": pred_cls == UNKNOWN_CLASS,
                "pred_prob": float(p[pred_cls]),
                "top5_class_ids": [int(c) for c in top5],
                "top5_token_ids": [c2t(int(c)) for c in top5],
                "top5_probs": [float(p[int(c)]) for c in top5],
                "probabilities": p.tolist(),
            }
        )
    return {
        "format": MAGIC.decode("ascii"),
        "context_len": CONTEXT_LEN,
        "vocab_size": VOCAB_SIZE,
        "unknown_class": UNKNOWN_CLASS,
        "num_classes": NUM_CLASSES,
        "count": len(samples),
        "samples": samples,
    }


def train_worker(cfg: dict, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, q: mp.Queue) -> None:
    try:
        t0 = time.monotonic()
        dev_idx = cfg["device_idx"]
        seed = cfg["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.set_device(dev_idx)
        torch.cuda.manual_seed_all(seed)
        device = torch.device(f"cuda:{dev_idx}")
        gpu_name = torch.cuda.get_device_name(dev_idx)

        # Keep entire compact dataset resident on T4 VRAM (tiny: ~35 MB total!)
        x_tr_t = torch.from_numpy(x_train).to(device=device, dtype=torch.long)
        y_tr_t = torch.from_numpy(y_train).to(device=device, dtype=torch.long)
        x_va_t = torch.from_numpy(x_val).to(device=device, dtype=torch.long)
        y_va_t = torch.from_numpy(y_val).to(device=device, dtype=torch.long)

        model = DraftLM().to(device)
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
        )
        epochs = cfg["epochs"]
        bs = cfg["batch_size"]
        lr_max = cfg["learning_rate"]
        lr_min = cfg["min_lr"]
        n_train = int(y_tr_t.size(0))

        best_loss = float("inf")
        best_epoch = -1
        best_state: dict[str, torch.Tensor] | None = None
        best_eval: dict | None = None
        history = []

        gen = torch.Generator(device=device)
        gen.manual_seed(seed)

        for epoch in range(1, epochs + 1):
            ep0 = time.monotonic()
            # Cosine LR per epoch
            prog = (epoch - 1) / max(1, epochs - 1)
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr

            model.train()
            perm = torch.randperm(n_train, generator=gen, device=device)
            running_loss = 0.0
            for start in range(0, n_train, bs):
                idx = perm[start : start + bs]
                xb = x_tr_t[idx]
                yb = y_tr_t[idx]
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb), yb, label_smoothing=cfg["label_smoothing"])
                loss.backward()
                opt.step()
                running_loss += float(loss.item()) * int(idx.size(0))

            train_loss = running_loss / n_train
            val_m = evaluate_device(model, x_va_t, y_va_t)
            ep_s = time.monotonic() - ep0
            history.append(
                {
                    "epoch": epoch,
                    "lr": lr,
                    "train_loss": train_loss,
                    "val_loss": val_m["val_loss"],
                    "val_top1_all_unknown_miss": val_m["top1_all_unknown_miss"],
                    "val_top1_known_only": val_m["top1_known_targets_only"],
                    "duration_sec": ep_s,
                }
            )
            print(
                f"[{cfg['name']} | {gpu_name}] ep {epoch:02d}/{epochs} lr={lr:.5f} "
                f"tr={train_loss:.5f} va={val_m['val_loss']:.5f} "
                f"top1={val_m['top1_all_unknown_miss']:.5f} ({ep_s:.1f}s)",
                flush=True,
            )
            if val_m["val_loss"] < best_loss:
                best_loss = float(val_m["val_loss"])
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_eval = val_m

        ckpt_path = OUT_DIR / f"cand_{dev_idx}.pt"
        torch.save(best_state, ckpt_path)
        q.put(
            {
                "ok": True,
                "name": cfg["name"],
                "device_idx": dev_idx,
                "gpu_name": gpu_name,
                "cfg": cfg,
                "best_val_loss": best_loss,
                "best_epoch": best_epoch,
                "best_eval": best_eval,
                "history": history,
                "duration_sec": time.monotonic() - t0,
                "ckpt_path": str(ckpt_path),
            }
        )
    except Exception as exc:
        q.put({"ok": False, "name": cfg["name"], "device_idx": cfg["device_idx"], "error": repr(exc)})


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Strictly require dual Tesla T4 GPUs
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: expected 2x Tesla T4 GPUs")
    n_gpu = torch.cuda.device_count()
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpu)]
    print(f"Detected {n_gpu} GPUs: {gpu_names}", flush=True)
    if n_gpu < 2 or not all("T4" in gpu_names[i] for i in range(2)):
        raise RuntimeError(f"Expected 2x Tesla T4 GPUs, got: {gpu_names}")

    print(f"Fetching tokenizer from {TOKENIZER_URL}", flush=True)
    tok_bytes, tok_sha = fetch_bytes(TOKENIZER_URL, expected_sha256=TOKENIZER_SHA256)
    tokenizer, special_ids = load_tokenizer(tok_bytes)
    print(f"Tokenizer verified (sha256={tok_sha[:12]}..., special_ids={len(special_ids)})", flush=True)

    print("Fetching OASST1 train and validation parquet...", flush=True)
    train_bytes, train_sha = fetch_bytes(OASST1_TRAIN_URL)
    val_bytes, val_sha = fetch_bytes(OASST1_VAL_URL)

    seen_hashes: set[str] = set()
    train_msgs, train_trees, train_stats = extract_assistant_messages(
        train_bytes, tokenizer, special_ids, None, seen_hashes
    )
    val_msgs, val_trees, val_stats = extract_assistant_messages(
        val_bytes, tokenizer, special_ids, train_trees, seen_hashes
    )
    del train_bytes, val_bytes, tok_bytes

    if train_trees & val_trees:
        raise RuntimeError("Train/val conversation trees are not disjoint")

    vocab_ids, id_to_class = build_vocab(train_msgs)
    x_train_all, y_train_all = build_examples(train_msgs, id_to_class)
    x_val, y_val = build_examples(val_msgs, id_to_class)
    del train_msgs, val_msgs

    train_examples_raw = len(y_train_all)
    cap_applied = False
    if train_examples_raw > MAX_TRAIN_EXAMPLES:
        rng = np.random.default_rng(42)
        sel = rng.choice(train_examples_raw, size=MAX_TRAIN_EXAMPLES, replace=False)
        sel.sort()
        x_train, y_train = x_train_all[sel], y_train_all[sel]
        cap_applied = True
    else:
        x_train, y_train = x_train_all, y_train_all
    del x_train_all, y_train_all

    print(
        f"Prepared train={len(y_train)} (raw={train_examples_raw}, capped={cap_applied}), "
        f"val={len(y_val)}, trees=({len(train_trees)}, {len(val_trees)})",
        flush=True,
    )

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=train_worker, args=(cfg, x_train, y_train, x_val, y_val, q))
        for cfg in CANDIDATES
    ]
    for p in procs:
        p.start()
    results = [q.get() for _ in procs]
    for p in procs:
        p.join()

    for r in results:
        if not r.get("ok"):
            raise RuntimeError(f"Candidate {r.get('name')} failed: {r.get('error')}")

    results.sort(key=lambda r: r["best_val_loss"])
    winner = results[0]
    print(
        f"WINNER: {winner['name']} on {winner['gpu_name']} "
        f"val_loss={winner['best_val_loss']:.5f} "
        f"top1={winner['best_eval']['top1_all_unknown_miss']:.5f} "
        f"(epoch {winner['best_epoch']})",
        flush=True,
    )

    model = DraftLM()
    model.load_state_dict(torch.load(winner["ckpt_path"], map_location="cpu"))
    draft_info = export_draft_bin(model, vocab_ids, DRAFT_BIN_PATH)
    parity = build_parity(model, vocab_ids, x_val, y_val, count=PARITY_COUNT)
    PARITY_PATH.write_text(json.dumps(parity, indent=2), encoding="utf-8")

    # Remove intermediate .pt checkpoints so output stays clean
    for r in results:
        Path(r["ckpt_path"]).unlink(missing_ok=True)

    metrics = {
        "model": {
            "magic": MAGIC.decode("ascii"),
            "context_len": CONTEXT_LEN,
            "vocab_size": VOCAB_SIZE,
            "unknown_class": UNKNOWN_CLASS,
            "num_classes": NUM_CLASSES,
            "embed_dim": EMBED_DIM,
            "hidden1_dim": HIDDEN1_DIM,
            "hidden2_dim": HIDDEN2_DIM,
            "activation_dense1": "relu",
            "activation_dense2": "linear",
            "activation_out": "linear",
            "draft_bin": draft_info,
        },
        "training": {
            "accelerator": "2x Tesla T4",
            "winner": winner["name"],
            "winner_cfg": winner["cfg"],
            "best_epoch": winner["best_epoch"],
            "total_duration_sec": time.monotonic() - t0,
            "candidates": [
                {
                    "name": r["name"],
                    "gpu_name": r["gpu_name"],
                    "cfg": r["cfg"],
                    "best_val_loss": r["best_val_loss"],
                    "best_epoch": r["best_epoch"],
                    "top1_all_unknown_miss": r["best_eval"]["top1_all_unknown_miss"],
                    "top1_known_targets_only": r["best_eval"]["top1_known_targets_only"],
                    "duration_sec": r["duration_sec"],
                    "history": r["history"],
                }
                for r in results
            ],
        },
        "validation": winner["best_eval"],
        "split": {
            "train_trees": len(train_trees),
            "val_trees": len(val_trees),
            "disjoint_trees_verified": True,
            "train_examples_raw": train_examples_raw,
            "train_examples_used": len(y_train),
            "train_cap_max": MAX_TRAIN_EXAMPLES,
            "train_cap_applied": cap_applied,
            "val_examples_used": len(y_val),
            "train_filter_stats": train_stats,
            "val_filter_stats": val_stats,
        },
        "provenance": {
            "tokenizer_url": TOKENIZER_URL,
            "tokenizer_sha256": tok_sha,
            "oasst1_train_url": OASST1_TRAIN_URL,
            "oasst1_train_sha256": train_sha,
            "oasst1_validation_url": OASST1_VAL_URL,
            "oasst1_validation_sha256": val_sha,
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "raw_data_saved": False,
        },
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Wrote {DRAFT_BIN_PATH} ({draft_info['bytes']} bytes), {METRICS_PATH}, {PARITY_PATH}", flush=True)


if __name__ == "__main__":
    main()
