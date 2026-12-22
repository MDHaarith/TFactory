#!/usr/bin/env python3
"""Offline validator for XEDRAFT1 tiny draft artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

MAGIC = b"XEDRAFT1"
VOCAB_SIZE = 4096
UNKNOWN_CLASS = VOCAB_SIZE
NUM_CLASSES = VOCAB_SIZE + 1
MAX_TOKEN_ID = 248045
CONTEXT_LEN = 8
EMBED_DIM = 48
HIDDEN1_DIM = 256
HIDDEN2_DIM = 64
PARITY_COUNT = 10
PROB_TOL = 2e-5
PINNED_TOKENIZER_SHA256 = (
    "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
)
GOLD_THRESHOLDS = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8)

EXPECTED_FLOAT_COUNT = (
    NUM_CLASSES * EMBED_DIM
    + HIDDEN1_DIM * (CONTEXT_LEN * EMBED_DIM)
    + HIDDEN1_DIM
    + HIDDEN2_DIM * HIDDEN1_DIM
    + HIDDEN2_DIM
    + NUM_CLASSES * HIDDEN2_DIM
    + NUM_CLASSES
)
EXPECTED_BIN_BYTES = len(MAGIC) + VOCAB_SIZE * 4 + EXPECTED_FLOAT_COUNT * 4

_TIMING_RE = re.compile(
    r"timing:\s+count=(\d+)\s+total_us=([0-9.]+)\s+us_per_pred=([0-9.]+)"
)
_HEX_RE = re.compile(r"^[0-9a-fA-F]+$")
_INT_RE = re.compile(r"^[0-9]+$")


class ValidationError(RuntimeError):
    """Raised when any draft artifact or gold file fails validation."""


def default_predictor_path() -> Path:
    root = Path(os.environ.get("ROOT", str(Path.home() / ".cache" / "q4xe")))
    out = Path(os.environ.get("OUT", str(root / "slingshot_lab_build")))
    return out / "tiny_predict"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_metrics_and_bin(draft_dir: Path) -> tuple[Path, dict]:
    draft_bin = draft_dir / "draft.bin"
    metrics_path = draft_dir / "metrics.json"
    if not draft_bin.is_file():
        raise ValidationError(f"missing {draft_bin}")
    if not metrics_path.is_file():
        raise ValidationError(f"missing {metrics_path}")

    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationError(f"invalid metrics.json: {exc}") from exc
    if not isinstance(metrics, dict):
        raise ValidationError("metrics.json must be a JSON object")

    prov = metrics.get("provenance")
    if not isinstance(prov, dict):
        raise ValidationError("metrics.json missing provenance object")
    tok_sha = prov.get("tokenizer_sha256")
    if tok_sha != PINNED_TOKENIZER_SHA256:
        raise ValidationError(
            f"tokenizer_sha256 mismatch: expected {PINNED_TOKENIZER_SHA256}, got {tok_sha!r}"
        )

    model = metrics.get("model")
    if not isinstance(model, dict):
        raise ValidationError("metrics.json missing model object")
    if model.get("magic") != MAGIC.decode("ascii"):
        raise ValidationError(f"unexpected model magic in metrics.json: {model.get('magic')!r}")
    if model.get("context_len") != CONTEXT_LEN:
        raise ValidationError(f"unexpected context_len: {model.get('context_len')!r}")
    if model.get("vocab_size") != VOCAB_SIZE:
        raise ValidationError(f"unexpected vocab_size: {model.get('vocab_size')!r}")
    if model.get("unknown_class") != UNKNOWN_CLASS:
        raise ValidationError(f"unexpected unknown_class: {model.get('unknown_class')!r}")
    if model.get("num_classes") != NUM_CLASSES:
        raise ValidationError(f"unexpected num_classes: {model.get('num_classes')!r}")

    draft_info = model.get("draft_bin")
    if not isinstance(draft_info, dict):
        raise ValidationError("metrics.json missing model.draft_bin object")

    actual_size = draft_bin.stat().st_size
    expected_size = draft_info.get("bytes")
    if actual_size != EXPECTED_BIN_BYTES:
        raise ValidationError(
            f"draft.bin size mismatch: expected {EXPECTED_BIN_BYTES}, got {actual_size}"
        )
    if expected_size != EXPECTED_BIN_BYTES:
        raise ValidationError(
            f"metrics.json draft_bin.bytes mismatch: expected {EXPECTED_BIN_BYTES}, got {expected_size!r}"
        )
    if draft_info.get("float_count") != EXPECTED_FLOAT_COUNT:
        raise ValidationError(
            f"metrics.json draft_bin.float_count mismatch: "
            f"expected {EXPECTED_FLOAT_COUNT}, got {draft_info.get('float_count')!r}"
        )

    with draft_bin.open("rb") as f:
        header = f.read(len(MAGIC))
    if header != MAGIC:
        raise ValidationError(f"draft.bin bad magic header: {header!r}")

    actual_sha = sha256_file(draft_bin)
    expected_sha = draft_info.get("sha256")
    if not isinstance(expected_sha, str) or actual_sha != expected_sha:
        raise ValidationError(
            f"draft.bin sha256 mismatch: expected {expected_sha!r}, got {actual_sha}"
        )

    return draft_bin, {
        "bytes": actual_size,
        "sha256": actual_sha,
        "tokenizer_sha256": tok_sha,
    }


def validate_parity_schema(draft_dir: Path) -> list[dict]:
    parity_path = draft_dir / "parity.json"
    if not parity_path.is_file():
        raise ValidationError(f"missing {parity_path}")
    try:
        parity = json.loads(parity_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationError(f"invalid parity.json: {exc}") from exc
    if not isinstance(parity, dict):
        raise ValidationError("parity.json must be a JSON object")

    if parity.get("format") != MAGIC.decode("ascii"):
        raise ValidationError(f"unexpected parity format: {parity.get('format')!r}")
    if parity.get("context_len") != CONTEXT_LEN:
        raise ValidationError(f"unexpected parity context_len: {parity.get('context_len')!r}")
    if parity.get("vocab_size") != VOCAB_SIZE:
        raise ValidationError(f"unexpected parity vocab_size: {parity.get('vocab_size')!r}")
    if parity.get("unknown_class") != UNKNOWN_CLASS:
        raise ValidationError(f"unexpected parity unknown_class: {parity.get('unknown_class')!r}")
    if parity.get("num_classes") != NUM_CLASSES:
        raise ValidationError(f"unexpected parity num_classes: {parity.get('num_classes')!r}")

    samples = parity.get("samples")
    if (
        parity.get("count") != PARITY_COUNT
        or not isinstance(samples, list)
        or len(samples) != PARITY_COUNT
    ):
        raise ValidationError(
            f"parity.json must contain exactly {PARITY_COUNT} samples"
        )

    for idx, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ValidationError(f"parity sample {idx} is not an object")
        ctx_toks = sample.get("context_token_ids")
        ctx_cls = sample.get("context_class_ids")
        if not isinstance(ctx_toks, list) or len(ctx_toks) != CONTEXT_LEN:
            raise ValidationError(
                f"parity sample {idx}: context_token_ids must have length {CONTEXT_LEN}"
            )
        if not isinstance(ctx_cls, list) or len(ctx_cls) != CONTEXT_LEN:
            raise ValidationError(
                f"parity sample {idx}: context_class_ids must have length {CONTEXT_LEN}"
            )
        for pos, (tid, cid) in enumerate(zip(ctx_toks, ctx_cls)):
            if not is_strict_int(tid) or not (tid == -1 or 0 <= tid < MAX_TOKEN_ID):
                raise ValidationError(
                    f"parity sample {idx} pos {pos}: invalid context token_id {tid!r}"
                )
            if not is_strict_int(cid) or not (0 <= cid <= UNKNOWN_CLASS):
                raise ValidationError(
                    f"parity sample {idx} pos {pos}: invalid context class_id {cid!r}"
                )
            if (cid == UNKNOWN_CLASS) != (tid == -1):
                raise ValidationError(
                    f"parity sample {idx} pos {pos}: context class/token unknown mismatch"
                )

        pred_tok = sample.get("pred_token_id")
        pred_cls = sample.get("pred_class_id")
        pred_prob = sample.get("pred_prob")
        if not is_strict_int(pred_tok) or not (pred_tok == -1 or 0 <= pred_tok < MAX_TOKEN_ID):
            raise ValidationError(f"parity sample {idx}: invalid pred_token_id {pred_tok!r}")
        if not is_strict_int(pred_cls) or not (0 <= pred_cls <= UNKNOWN_CLASS):
            raise ValidationError(f"parity sample {idx}: invalid pred_class_id {pred_cls!r}")
        if (pred_cls == UNKNOWN_CLASS) != (pred_tok == -1):
            raise ValidationError(f"parity sample {idx}: pred class/token unknown mismatch")
        if "abstain" in sample and sample["abstain"] != (pred_tok == -1):
            raise ValidationError(f"parity sample {idx}: abstain flag mismatch")
        if (
            isinstance(pred_prob, bool)
            or not isinstance(pred_prob, (int, float))
            or not math.isfinite(pred_prob)
            or not (0.0 <= float(pred_prob) <= 1.0)
        ):
            raise ValidationError(f"parity sample {idx}: invalid pred_prob {pred_prob!r}")

    return samples


def run_predictor(
    predictor: Path, draft_bin: Path, contexts: list[list[int]]
) -> tuple[list[tuple[int, float]], float]:
    if not predictor.is_file():
        raise ValidationError(f"missing predictor binary: {predictor}")
    payload = "".join(" ".join(str(t) for t in ctx) + "\n" for ctx in contexts)
    proc = subprocess.run(
        [str(predictor), str(draft_bin)],
        input=payload,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise ValidationError(
            f"predictor failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )

    lines = proc.stdout.splitlines()
    if len(lines) != len(contexts):
        raise ValidationError(
            f"predictor output line count mismatch: expected {len(contexts)}, got {len(lines)}"
        )

    preds: list[tuple[int, float]] = []
    for idx, line in enumerate(lines):
        parts = line.split()
        if len(parts) != 2:
            raise ValidationError(f"malformed predictor output line {idx}: {line!r}")
        try:
            tok = int(parts[0], 10)
            prob = float(parts[1])
        except ValueError as exc:
            raise ValidationError(
                f"non-numeric predictor output line {idx}: {line!r}"
            ) from exc
        if not math.isfinite(prob):
            raise ValidationError(f"non-finite predictor probability at line {idx}: {prob!r}")
        preds.append((tok, prob))

    match = _TIMING_RE.search(proc.stderr)
    if not match:
        raise ValidationError(
            f"predictor stderr missing timing line: {proc.stderr.strip()!r}"
        )
    count = int(match.group(1))
    if count != len(contexts):
        raise ValidationError(
            f"predictor timing count mismatch: expected {len(contexts)}, got {count}"
        )
    us_per_pred = float(match.group(3))
    return preds, us_per_pred


def parse_gold_file(path: Path) -> tuple[str, str, list[int]]:
    if not path.is_file():
        raise ValidationError(f"missing gold file: {path}")
    text = path.read_text(encoding="utf-8")
    gold_hash: str | None = None
    gold_stop: str | None = None
    ids: list[int] = []
    in_body = False

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            raise ValidationError(f"{path}:{line_no}: unexpected blank line")
        if stripped.startswith("#"):
            if in_body:
                raise ValidationError(f"{path}:{line_no}: header directive after token IDs")
            for tok in stripped.split():
                if tok.startswith("#hash="):
                    val = tok[len("#hash=") :]
                    if gold_hash is not None or not _HEX_RE.match(val):
                        raise ValidationError(f"{path}:{line_no}: bad gold hash directive")
                    gold_hash = val
                elif tok.startswith("#stop="):
                    val = tok[len("#stop=") :]
                    if gold_stop is not None or val not in ("length", "eog"):
                        raise ValidationError(f"{path}:{line_no}: bad gold stop directive")
                    gold_stop = val
                else:
                    raise ValidationError(f"{path}:{line_no}: unexpected header token")
            continue

        in_body = True
        if not _INT_RE.match(stripped):
            raise ValidationError(f"{path}:{line_no}: malformed token ID")
        tid = int(stripped, 10)
        if tid < 0 or tid >= MAX_TOKEN_ID:
            raise ValidationError(f"{path}:{line_no}: token ID out of range")
        ids.append(tid)

    if gold_hash is None or gold_stop is None:
        raise ValidationError(f"{path}: missing required #hash= or #stop= header")
    return gold_hash, gold_stop, ids


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate XEDRAFT1 draft.bin, parity.json, metrics.json, and optional gold token files."
    )
    parser.add_argument(
        "--dir",
        required=True,
        type=Path,
        help="Directory containing draft.bin, parity.json, and metrics.json",
    )
    parser.add_argument(
        "--predictor",
        type=Path,
        default=None,
        help="Path to tiny_predict binary (default: $OUT/tiny_predict)",
    )
    parser.add_argument(
        "--gold",
        action="append",
        default=[],
        type=Path,
        help="Repeatable path to strict local #hash=... #stop=... newline token IDs file",
    )
    args = parser.parse_args(argv)

    predictor = args.predictor if args.predictor is not None else default_predictor_path()

    try:
        draft_bin, bin_info = validate_metrics_and_bin(args.dir)
        samples = validate_parity_schema(args.dir)
        parity_contexts = [s["context_token_ids"] for s in samples]
        parity_preds, parity_us = run_predictor(predictor, draft_bin, parity_contexts)

        max_prob_diff = 0.0
        for idx, (sample, (cpp_tok, cpp_prob)) in enumerate(zip(samples, parity_preds)):
            exp_tok = sample["pred_token_id"]
            exp_prob = float(sample["pred_prob"])
            if cpp_tok != exp_tok:
                raise ValidationError(
                    f"parity sample {idx} token mismatch: expected {exp_tok}, got {cpp_tok}"
                )
            diff = abs(cpp_prob - exp_prob)
            if diff > max_prob_diff:
                max_prob_diff = diff
            if diff > PROB_TOL:
                raise ValidationError(
                    f"parity sample {idx} prob mismatch: expected {exp_prob:.8g}, "
                    f"got {cpp_prob:.8g} (diff={diff:.3e} > {PROB_TOL:.3e})"
                )

        print(
            f"PASS: draft.bin bytes={bin_info['bytes']} sha256={bin_info['sha256'][:12]}... "
            f"tokenizer_sha256={bin_info['tokenizer_sha256'][:12]}..."
        )
        print(
            f"PASS: parity count={len(samples)} max_prob_diff={max_prob_diff:.3e} "
            f"tol={PROB_TOL:.1e} us_per_pred={parity_us:.3f}"
        )

        if args.gold:
            all_contexts: list[list[int]] = []
            all_targets: list[int] = []
            file_summaries: list[tuple[str, str, int]] = []
            for gpath in args.gold:
                ghash, gstop, ids = parse_gold_file(gpath)
                n_win = max(0, len(ids) - CONTEXT_LEN)
                for i in range(CONTEXT_LEN, len(ids)):
                    all_contexts.append(ids[i - CONTEXT_LEN : i])
                    all_targets.append(ids[i])
                file_summaries.append((ghash, gstop, n_win))

            gold_preds, gold_us = run_predictor(predictor, draft_bin, all_contexts)
            total_win = len(all_targets)
            print(
                f"GOLD: files={len(file_summaries)} windows={total_win} "
                f"us_per_pred={gold_us:.3f}"
            )
            for thresh in GOLD_THRESHOLDS:
                non_abstain = 0
                correct = 0
                for (ptok, pprob), tgt in zip(gold_preds, all_targets):
                    if ptok != -1 and pprob >= thresh:
                        non_abstain += 1
                        if ptok == tgt:
                            correct += 1
                coverage = (non_abstain / total_win) if total_win else 0.0
                acc = (correct / non_abstain) if non_abstain else 0.0
                print(
                    f"  p>={thresh:g}: coverage={coverage:.4f} ({non_abstain}/{total_win}) "
                    f"correct_non_abstain={acc:.4f} ({correct}/{non_abstain})"
                )

        return 0
    except ValidationError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
