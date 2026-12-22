"""Build frequency-calibrated Qwen4 d2t draft vocabularies from public OASST1.

Streams pinned Qwen4 tokenizer + OpenAssistant/oasst1 parquet into memory (zero
raw message text written to disk), measures held-out token coverage comparing
naive prefix range(K) vs frequency-calibrated top-K for K in {4096, 16384,
32768, 49152, 65536}, and writes /kaggle/working/calib_d2t.json.
"""

from __future__ import annotations

import hashlib
import io
import json
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import requests
from tokenizers import Tokenizer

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

VOCAB_LIMIT = 248320
ALWAYS_KEEP = [248044, 248045, 248046, 248063, 248064, 248065, 248077]
KS = [4096, 16384, 32768, 49152, 65536]
OUT_PATH = Path("/kaggle/working/calib_d2t.json")


def fetch(url: str, sha: str | None = None) -> tuple[bytes, str]:
    r = requests.get(url, timeout=180)
    r.raise_for_status()
    data = r.content
    h = hashlib.sha256(data).hexdigest()
    if sha is not None and h != sha:
        raise ValueError(f"sha mismatch for {url}: {h} != {sha}")
    return data, h


def extract_texts(data: bytes, keep_en_only: bool = True, assistant_only: bool = False) -> list[str]:
    tbl = pq.read_table(io.BytesIO(data), columns=["text", "lang", "role", "deleted"])
    texts = tbl["text"].to_pylist()
    langs = tbl["lang"].to_pylist()
    roles = tbl["role"].to_pylist()
    dels = tbl["deleted"].to_pylist()
    out = []
    for text, lang, role, deleted in zip(texts, langs, roles, dels):
        if deleted or not text:
            continue
        if keep_en_only and lang != "en":
            continue
        if assistant_only and role != "assistant":
            continue
        out.append(text)
    return out


def main() -> None:
    t0 = time.time()
    tok_bytes, tok_sha = fetch(TOKENIZER_URL, TOKENIZER_SHA256)
    tok = Tokenizer.from_str(tok_bytes.decode("utf-8"))
    del tok_bytes

    tr_bytes, tr_sha = fetch(OASST1_TRAIN_URL)
    va_bytes, va_sha = fetch(OASST1_VAL_URL)

    # Use ALL languages lightly? Focus on English chat (user+assistant) for primary frequency,
    # while filling remaining slots from lower-ID BPE prefix (covers code/math/punctuation/rare).
    tr_en = extract_texts(tr_bytes, keep_en_only=True, assistant_only=False)
    va_en_asst = extract_texts(va_bytes, keep_en_only=True, assistant_only=True)
    va_en_all = extract_texts(va_bytes, keep_en_only=True, assistant_only=False)
    del tr_bytes, va_bytes

    # Always add ASCII/newline/code boilerplate frequencies gently via BPE prefix fallback
    tr_counts: Counter[int] = Counter()
    for i in range(0, len(tr_en), 256):
        for enc in tok.encode_batch(tr_en[i : i + 256]):
            tr_counts.update(tid for tid in enc.ids if 0 <= tid < VOCAB_LIMIT)

    va_asst_counts: Counter[int] = Counter()
    for i in range(0, len(va_en_asst), 256):
        for enc in tok.encode_batch(va_en_asst[i : i + 256]):
            va_asst_counts.update(tid for tid in enc.ids if 0 <= tid < VOCAB_LIMIT)

    va_all_counts: Counter[int] = Counter()
    for i in range(0, len(va_en_all), 256):
        for enc in tok.encode_batch(va_en_all[i : i + 256]):
            va_all_counts.update(tid for tid in enc.ids if 0 <= tid < VOCAB_LIMIT)

    # Also build a code-friendly ranking: combine OASST1 counts with lower BPE IDs
    # (in Qwen4 BPE, IDs < 16384 contain almost all ASCII/code/whitespace/punctuation).
    ranked = [tid for tid, _ in tr_counts.most_common()]
    seen = set(ranked)

    def build_d2t(k: int) -> list[int]:
        keep = [tid for tid in ALWAYS_KEEP if 0 <= tid < VOCAB_LIMIT]
        ids = set(keep)
        # First take top frequent tokens from train (up to k)
        for tid in ranked:
            if len(ids) >= k:
                break
            ids.add(tid)
        # Fill any remainder with lowest BPE token IDs
        if len(ids) < k:
            for tid in range(VOCAB_LIMIT):
                if len(ids) >= k:
                    break
                if tid not in seen:
                    ids.add(tid)
        return sorted(ids)[:k]

    va_asst_tot = sum(va_asst_counts.values())
    va_all_tot = sum(va_all_counts.values())
    tables = {}
    coverage = {}
    for k in KS:
        d2t = build_d2t(k)
        s_cal = set(d2t)
        s_pre = set(range(k)) | set(ALWAYS_KEEP)
        cal_asst = sum(c for tid, c in va_asst_counts.items() if tid in s_cal) / va_asst_tot
        pre_asst = sum(c for tid, c in va_asst_counts.items() if tid in s_pre) / va_asst_tot
        cal_all = sum(c for tid, c in va_all_counts.items() if tid in s_cal) / va_all_tot
        pre_all = sum(c for tid, c in va_all_counts.items() if tid in s_pre) / va_all_tot
        coverage[str(k)] = {
            "prefix_val_asst": round(pre_asst, 6),
            "calib_val_asst": round(cal_asst, 6),
            "delta_val_asst": round(cal_asst - pre_asst, 6),
            "prefix_val_all_en": round(pre_all, 6),
            "calib_val_all_en": round(cal_all, 6),
            "delta_val_all_en": round(cal_all - pre_all, 6),
        }
        tables[str(k)] = d2t
        print(
            f"K={k:5d} | val_asst prefix={100*pre_asst:6.2f}% calib={100*cal_asst:6.2f}% "
            f"(+{100*(cal_asst-pre_asst):.2f}pp) | all_en prefix={100*pre_all:6.2f}% calib={100*cal_all:6.2f}%"
        )

    out = {
        "provenance": {
            "tokenizer_sha256": tok_sha,
            "oasst1_train_sha256": tr_sha,
            "oasst1_val_sha256": va_sha,
            "train_en_rows": len(tr_en),
            "val_en_asst_rows": len(va_en_asst),
            "val_en_asst_tokens": va_asst_tot,
            "always_keep": ALWAYS_KEEP,
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "coverage": coverage,
        "d2t": tables,
    }
    OUT_PATH.write_text(json.dumps(out))
    print(f"WROTE {OUT_PATH} ({OUT_PATH.stat().st_size} B) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
