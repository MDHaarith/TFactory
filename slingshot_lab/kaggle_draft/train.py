"""Standalone CPU pretraining script for the Slingshot Qwen4 chat draft model.

Fetches the pinned Qwen4-35B-A3B tokenizer and OpenAssistant/oasst1 parquet
splits into memory, trains a deterministic 3-epoch PyTorch CPU next-token
neural language model, and writes:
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
import os
import random
import struct
import time
from collections import Counter
from pathlib import Path

# Constrain BLAS/OpenMP threads before importing numpy/torch.
MAX_THREADS = 4
os.environ.setdefault("OMP_NUM_THREADS", str(MAX_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(MAX_THREADS))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(MAX_THREADS))
os.environ.setdefault("NUMEXPR_NUM_THREADS", str(MAX_THREADS))

import numpy as np
import pyarrow.parquet as pq
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

# ---------------------------------------------------------------------------
# Pinned inputs and contract constants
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

MAX_TRAIN_EXAMPLES = 1_600_000
BATCH_SIZE = 1024
EPOCHS = 3
LEARNING_RATE = 3e-3
WEIGHT_DECAY = 1e-2
SEED = 42
REQUEST_TIMEOUT_SEC = 180
PARITY_COUNT = 10

OUT_DIR = Path("/kaggle/working")
DRAFT_BIN_PATH = OUT_DIR / "draft.bin"
METRICS_PATH = OUT_DIR / "metrics.json"
PARITY_PATH = OUT_DIR / "parity.json"


# ---------------------------------------------------------------------------
# Reproducibility helpers
# ---------------------------------------------------------------------------
def configure_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cpu_threads = min(MAX_THREADS, max(1, os.cpu_count() or 1))
    torch.set_num_threads(cpu_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True, warn_only=True)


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
    tokenizer = Tokenizer.from_str(tok_text)
    return tokenizer, special_ids


# ---------------------------------------------------------------------------
# Dataset extraction and windowing (in memory, no raw text persisted)
# ---------------------------------------------------------------------------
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

    # Deterministic tie-breaking: descending count, ascending token ID.
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    top = [tid for tid, _ in ordered[:VOCAB_SIZE]]
    if len(top) != VOCAB_SIZE:
        raise ValueError(
            f"Expected {VOCAB_SIZE} distinct vocab tokens, found only {len(top)}"
        )
    if len(set(top)) != VOCAB_SIZE:
        raise ValueError("Vocab contains duplicate token IDs")
    if any(tid < 0 or tid >= MAX_TOKEN_ID for tid in top):
        raise ValueError("Vocab contains token ID outside [0, 248045)")

    vocab_ids = np.asarray(top, dtype=np.uint32)
    id_to_class = {int(tid): idx for idx, tid in enumerate(top)}
    return vocab_ids, id_to_class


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
            # Target index i = 1..n, context col (CONTEXT_LEN - k) is token (i - k).
            if n >= k:
                # i goes from k..n => target row offset (k-1)..(n-1)
                x[write_idx + k - 1 : write_idx + n, CONTEXT_LEN - k] = mapped[
                    0 : n - k + 1
                ]
        y[write_idx : write_idx + n] = mapped[1:]
        write_idx += n

    if write_idx != total:
        raise RuntimeError(f"Example count mismatch: wrote {write_idx}, expected {total}")
    return x, y


# ---------------------------------------------------------------------------
# Model & binary serialization
# ---------------------------------------------------------------------------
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
        h = self.dense2(h)  # linear
        return self.out(h)  # linear logits


def export_draft_bin(model: DraftLM, vocab_ids: np.ndarray, path: Path) -> dict[str, int | str]:
    if vocab_ids.dtype != np.uint32 or vocab_ids.shape != (VOCAB_SIZE,):
        raise ValueError(f"Invalid vocab_ids array: {vocab_ids.dtype} {vocab_ids.shape}")
    if len(np.unique(vocab_ids)) != VOCAB_SIZE:
        raise ValueError("vocab_ids must contain 4096 distinct IDs")
    if int(vocab_ids.max()) >= MAX_TOKEN_ID:
        raise ValueError("vocab_ids contains token ID >= 248045")

    arrays: list[tuple[str, np.ndarray, tuple[int, ...]]] = [
        ("embedding", model.embedding.weight.detach().cpu().numpy(), (NUM_CLASSES, EMBED_DIM)),
        ("dense1.weight", model.dense1.weight.detach().cpu().numpy(), (HIDDEN1_DIM, CONTEXT_LEN * EMBED_DIM)),
        ("dense1.bias", model.dense1.bias.detach().cpu().numpy(), (HIDDEN1_DIM,)),
        ("dense2.weight", model.dense2.weight.detach().cpu().numpy(), (HIDDEN2_DIM, HIDDEN1_DIM)),
        ("dense2.bias", model.dense2.bias.detach().cpu().numpy(), (HIDDEN2_DIM,)),
        ("out.weight", model.out.weight.detach().cpu().numpy(), (NUM_CLASSES, HIDDEN2_DIM)),
        ("out.bias", model.out.bias.detach().cpu().numpy(), (NUM_CLASSES,)),
    ]

    expected_floats = 0
    buf = io.BytesIO()
    buf.write(MAGIC)
    buf.write(vocab_ids.astype("<u4", copy=False).tobytes(order="C"))
    for name, arr, shape in arrays:
        if arr.shape != shape:
            raise ValueError(f"Tensor {name} shape mismatch: {arr.shape} != {shape}")
        le = np.ascontiguousarray(arr, dtype="<f4")
        if not np.isfinite(le).all():
            raise ValueError(f"Tensor {name} contains non-finite values")
        buf.write(le.tobytes(order="C"))
        expected_floats += le.size

    payload = buf.getvalue()
    expected_size = len(MAGIC) + VOCAB_SIZE * 4 + expected_floats * 4
    if len(payload) != expected_size:
        raise RuntimeError(f"Binary size mismatch: {len(payload)} != {expected_size}")
    if struct.unpack("<8s", payload[:8])[0] != MAGIC:
        raise RuntimeError("Magic header verification failed")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return {
        "bytes": len(payload),
        "float_count": expected_floats,
        "sha256": sha256_bytes(payload),
    }


# ---------------------------------------------------------------------------
# Evaluation & parity dump
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(
    model: DraftLM,
    x_val: np.ndarray,
    y_val: np.ndarray,
    batch_size: int,
) -> dict[str, float | int | dict[str, float | int]]:
    model.eval()
    n = len(y_val)
    total_loss = 0.0
    correct_all_unknown_miss = 0
    pred_unknown_count = 0
    target_unknown_count = int(np.sum(y_val == UNKNOWN_CLASS))

    known_target_total = 0
    known_target_correct = 0

    thresholds = (0.5, 0.8)
    cov_counts = {t: 0 for t in thresholds}
    cov_correct = {t: 0 for t in thresholds}

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        xb = torch.from_numpy(x_val[start:end].astype(np.int64, copy=False))
        yb = torch.from_numpy(y_val[start:end].astype(np.int64, copy=False))
        logits = model(xb)
        loss = F.cross_entropy(logits, yb, reduction="sum")
        total_loss += float(loss.item())

        probs = F.softmax(logits, dim=-1)
        max_probs, preds = torch.max(probs, dim=-1)

        is_pred_known = preds != UNKNOWN_CLASS
        is_target_known = yb != UNKNOWN_CLASS
        is_match = preds == yb

        pred_unknown_count += int((~is_pred_known).sum().item())
        correct_all_unknown_miss += int((is_pred_known & is_match).sum().item())

        known_target_total += int(is_target_known.sum().item())
        known_target_correct += int((is_target_known & is_pred_known & is_match).sum().item())

        for t in thresholds:
            accepted = is_pred_known & (max_probs >= t)
            cov_counts[t] += int(accepted.sum().item())
            cov_correct[t] += int((accepted & is_match).sum().item())

    confidence = {}
    for t in thresholds:
        count = cov_counts[t]
        hits = cov_correct[t]
        confidence[f">={t:.1f}"] = {
            "count": count,
            "correct": hits,
            "coverage": count / n if n else 0.0,
            "precision": hits / count if count else 0.0,
        }

    return {
        "val_loss": total_loss / n if n else 0.0,
        "examples": n,
        "top1_all_unknown_miss": correct_all_unknown_miss / n if n else 0.0,
        "top1_known_targets_only": (
            known_target_correct / known_target_total if known_target_total else 0.0
        ),
        "target_unknown_count": target_unknown_count,
        "target_unknown_rate": target_unknown_count / n if n else 0.0,
        "pred_unknown_count": pred_unknown_count,
        "pred_unknown_rate": pred_unknown_count / n if n else 0.0,
        "confidence": confidence,
    }


@torch.no_grad()
def build_parity(
    model: DraftLM,
    vocab_ids: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    count: int = PARITY_COUNT,
) -> dict:
    model.eval()
    n = len(y_val)
    if n == 0:
        raise ValueError("Validation set is empty; cannot generate parity.json")
    actual = min(count, n)
    indices = np.linspace(0, n - 1, num=actual, dtype=np.int64).tolist()
    vocab_list = vocab_ids.tolist()

    def class_to_token(cid: int) -> int:
        return -1 if cid == UNKNOWN_CLASS else int(vocab_list[cid])

    xb = torch.from_numpy(x_val[indices].astype(np.int64, copy=False))
    logits = model(xb)
    probs = F.softmax(logits, dim=-1).cpu().numpy().astype(np.float32)

    samples = []
    for row_i, val_idx in enumerate(indices):
        ctx_cls = [int(c) for c in x_val[val_idx].tolist()]
        tgt_cls = int(y_val[val_idx])
        p = probs[row_i]
        pred_cls = int(np.argmax(p))
        pred_prob = float(p[pred_cls])
        top5_cls = np.argsort(-p)[:5].tolist()
        samples.append(
            {
                "val_index": int(val_idx),
                "context_class_ids": ctx_cls,
                "context_token_ids": [class_to_token(c) for c in ctx_cls],
                "target_class_id": tgt_cls,
                "target_token_id": class_to_token(tgt_cls),
                "pred_class_id": pred_cls,
                "pred_token_id": class_to_token(pred_cls),
                "abstain": pred_cls == UNKNOWN_CLASS,
                "pred_prob": pred_prob,
                "top5_class_ids": [int(c) for c in top5_cls],
                "top5_token_ids": [class_to_token(int(c)) for c in top5_cls],
                "top5_probs": [float(p[int(c)]) for c in top5_cls],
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


# ---------------------------------------------------------------------------
# Main training pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.monotonic()
    configure_determinism(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Fetching tokenizer from {TOKENIZER_URL}")
    tok_bytes, tok_sha = fetch_bytes(TOKENIZER_URL, expected_sha256=TOKENIZER_SHA256)
    tokenizer, special_ids = load_tokenizer(tok_bytes)
    print(f"Tokenizer verified (sha256={tok_sha[:12]}..., special_ids={len(special_ids)})")

    print(f"Fetching OASST1 train parquet from {OASST1_TRAIN_URL}")
    train_bytes, train_sha = fetch_bytes(OASST1_TRAIN_URL)
    print(f"Fetching OASST1 validation parquet from {OASST1_VAL_URL}")
    val_bytes, val_sha = fetch_bytes(OASST1_VAL_URL)

    seen_hashes: set[str] = set()
    train_msgs, train_trees, train_stats = extract_assistant_messages(
        train_bytes,
        tokenizer,
        special_ids,
        disallowed_tree_ids=None,
        seen_text_hashes=seen_hashes,
    )
    val_msgs, val_trees, val_stats = extract_assistant_messages(
        val_bytes,
        tokenizer,
        special_ids,
        disallowed_tree_ids=train_trees,
        seen_text_hashes=seen_hashes,
    )
    # Release raw parquet bytes promptly.
    del train_bytes, val_bytes, tok_bytes

    if train_trees & val_trees:
        raise RuntimeError("Train/validation conversation trees are not disjoint")

    vocab_ids, id_to_class = build_vocab(train_msgs)
    x_train_all, y_train_all = build_examples(train_msgs, id_to_class)
    x_val, y_val = build_examples(val_msgs, id_to_class)

    train_examples_raw = len(y_train_all)
    cap_applied = False
    if train_examples_raw > MAX_TRAIN_EXAMPLES:
        rng = np.random.default_rng(SEED)
        sel = rng.choice(train_examples_raw, size=MAX_TRAIN_EXAMPLES, replace=False)
        sel.sort()
        x_train = x_train_all[sel]
        y_train = y_train_all[sel]
        cap_applied = True
    else:
        x_train = x_train_all
        y_train = y_train_all
    del x_train_all, y_train_all, train_msgs, val_msgs

    n_train = len(y_train)
    n_val = len(y_val)
    print(
        f"Prepared examples: train={n_train} (raw={train_examples_raw}, capped={cap_applied}), "
        f"val={n_val}, train_trees={len(train_trees)}, val_trees={len(val_trees)}"
    )

    model = DraftLM()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    best_val_loss = float("inf")
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    best_eval: dict | None = None
    history: list[dict] = []

    for epoch in range(1, EPOCHS + 1):
        ep_start = time.monotonic()
        model.train()
        rng = np.random.default_rng(SEED + epoch)
        perm = rng.permutation(n_train)

        running_loss = 0.0
        for start in range(0, n_train, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            xb = torch.from_numpy(x_train[idx].astype(np.int64, copy=False))
            yb = torch.from_numpy(y_train[idx].astype(np.int64, copy=False))

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * len(idx)

        train_loss = running_loss / n_train if n_train else 0.0
        val_metrics = evaluate(model, x_val, y_val, BATCH_SIZE)
        ep_sec = time.monotonic() - ep_start

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_metrics["val_loss"],
                "val_top1_all_unknown_miss": val_metrics["top1_all_unknown_miss"],
                "duration_sec": ep_sec,
            }
        )
        print(
            f"Epoch {epoch}/{EPOCHS}: train_loss={train_loss:.5f} "
            f"val_loss={val_metrics['val_loss']:.5f} "
            f"top1={val_metrics['top1_all_unknown_miss']:.5f} "
            f"({ep_sec:.1f}s)"
        )

        if val_metrics["val_loss"] < best_val_loss:
            best_val_loss = float(val_metrics["val_loss"])
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_eval = val_metrics

    if best_state is None or best_eval is None:
        raise RuntimeError("Training completed without producing a valid checkpoint")

    model.load_state_dict(best_state)
    draft_info = export_draft_bin(model, vocab_ids, DRAFT_BIN_PATH)
    parity = build_parity(model, vocab_ids, x_val, y_val, count=PARITY_COUNT)
    PARITY_PATH.write_text(json.dumps(parity, indent=2), encoding="utf-8")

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
            "seed": SEED,
            "threads": torch.get_num_threads(),
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "best_epoch": best_epoch,
            "total_duration_sec": time.monotonic() - t0,
            "history": history,
        },
        "validation": best_eval,
        "split": {
            "train_trees": len(train_trees),
            "val_trees": len(val_trees),
            "disjoint_trees_verified": True,
            "train_examples_raw": train_examples_raw,
            "train_examples_used": n_train,
            "train_cap_max": MAX_TRAIN_EXAMPLES,
            "train_cap_applied": cap_applied,
            "val_examples_used": n_val,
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
    print(f"Wrote {DRAFT_BIN_PATH} ({draft_info['bytes']} bytes), {METRICS_PATH}, {PARITY_PATH}")


if __name__ == "__main__":
    main()
