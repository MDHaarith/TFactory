#!/usr/bin/env python3
"""Offline §2A analysis CLI for Project Inter Dimensional Slingshot.

Pure Python standard-library tool that:
  1. Parses p1 guard output logs (DF2_META, DF2_SUMMARY, DF2_ACCPOS, DF2_REJHIST).
  2. Computes V, E, T from run sums and 15 / 30 / 40 TPS deficits.
  3. Optionally solves the optimistic greedy hindsight DP over a matched
     per-prefix action CSV (valid exact PASS prefixes only), including optional
     width-switch, draft catch-up, and rollback costs.
  4. Rejects malformed, missing, or mismatched inputs and prevents FAIL/UNTESTED
     data from being reported as qualified results.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

TPS_TARGETS: Tuple[int, ...] = (15, 30, 40)
VALID_STATUSES = frozenset({"PASS", "FAIL", "UNTESTED"})

REQUIRED_SUMMARY_KEYS = (
    "status",
    "n",
    "req",
    "visible",
    "gen_steps",
    "stop",
    "rounds",
    "E",
    "T_ms",
    "proposed",
    "evaluated",
    "accepted_draft",
    "discarded",
    "nonfinite",
    "draft_ms",
    "verify_ms",
    "argmax_ms",
    "inject_ms",
    "decode_ms",
    "decode_tps",
    "gold_mis",
    "gold_first",
)

REQUIRED_ACTION_CSV_COLS = (
    "prefix_id",
    "width",
    "emitted",
    "cost_ms",
    "exact_match",
    "status",
)


class AnalysisError(ValueError):
    """Raised on malformed, missing, mismatched, or unqualified inputs."""


def _parse_kv_line(line: str, prefix: str) -> Dict[str, str]:
    body = line[len(prefix) :].strip()
    kv: Dict[str, str] = {}
    if not body:
        raise AnalysisError(f"Empty {prefix.strip()} line")
    for tok in body.split():
        if "=" not in tok:
            raise AnalysisError(f"Malformed token {tok!r} in {prefix.strip()} line")
        key, val = tok.split("=", 1)
        if not key:
            raise AnalysisError(f"Empty key in {prefix.strip()} line: {tok!r}")
        if key in kv:
            raise AnalysisError(f"Duplicate key {key!r} in {prefix.strip()} line")
        kv[key] = val
    return kv


def _req_float(kv: Dict[str, str], key: str, ctx: str, *, allow_neg: bool = False) -> float:
    if key not in kv:
        raise AnalysisError(f"Missing required field {key!r} in {ctx}")
    try:
        v = float(kv[key])
    except ValueError as exc:
        raise AnalysisError(f"Invalid float for {key!r}={kv[key]!r} in {ctx}") from exc
    if not math.isfinite(v):
        raise AnalysisError(f"Non-finite float for {key!r}={kv[key]!r} in {ctx}")
    if not allow_neg and v < 0.0:
        raise AnalysisError(f"Negative value for {key!r}={v} in {ctx}")
    return v


def _req_int(kv: Dict[str, str], key: str, ctx: str, *, min_val: int = 0) -> int:
    if key not in kv:
        raise AnalysisError(f"Missing required field {key!r} in {ctx}")
    try:
        v = int(kv[key])
    except ValueError as exc:
        raise AnalysisError(f"Invalid int for {key!r}={kv[key]!r} in {ctx}") from exc
    if v < min_val:
        raise AnalysisError(f"Value for {key!r}={v} below minimum {min_val} in {ctx}")
    return v


def _parse_bool(raw: str, ctx: str) -> bool:
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes"):
        return True
    if norm in ("0", "false", "no"):
        return False
    raise AnalysisError(f"Invalid boolean {raw!r} in {ctx}")


@dataclass
class GuardLogReport:
    path: str
    status: str
    qualified: bool
    qualification_note: str
    prompt_hash: Optional[str]
    width_b: Optional[int]
    max_draft: Optional[int]
    n_prompt: int
    req: int
    visible: int
    gen_steps: int
    stop: str
    rounds: int
    verify_ms: float
    draft_ms: float
    argmax_ms: float
    inject_ms: float
    decode_ms: float
    V_ms: float
    E: float
    T_ms: float
    decode_tps: float
    reported_E: float
    reported_T_ms: float
    reported_decode_tps: float
    deficits_ms: Dict[int, float]
    verifier_over_budget: Dict[int, Optional[bool]]
    nonfinite: int
    gold_mis: int
    gold_first: int
    proposed: int
    evaluated: int
    accepted_draft: int
    discarded: int
    accpos: Dict[str, float] = field(default_factory=dict)
    rejhist: Dict[str, int] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    serial_saving_ms_per_round: Optional[float] = None


def parse_guard_log(
    path: Path,
    *,
    allow_diagnostic: bool = False,
    expected_prompt_hash: Optional[str] = None,
) -> GuardLogReport:
    """Parse and validate a p1 guard *.output.log file."""
    if not path.exists() or not path.is_file():
        raise AnalysisError(f"Guard log not found: {path}")
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise AnalysisError(f"Cannot read guard log {path}: {exc}") from exc

    meta_lines: List[str] = []
    summary_lines: List[str] = []
    accpos_lines: List[str] = []
    rejhist_lines: List[str] = []

    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("DF2_META "):
            meta_lines.append(line)
        elif line.startswith("DF2_SUMMARY "):
            summary_lines.append(line)
        elif line.startswith("DF2_ACCPOS "):
            accpos_lines.append(line)
        elif line.startswith("DF2_REJHIST "):
            rejhist_lines.append(line)

    if len(summary_lines) == 0:
        raise AnalysisError(f"Missing DF2_SUMMARY line in {path}")
    if len(summary_lines) > 1:
        raise AnalysisError(f"Duplicate DF2_SUMMARY lines ({len(summary_lines)}) in {path}")
    if len(meta_lines) > 1:
        raise AnalysisError(f"Duplicate DF2_META lines ({len(meta_lines)}) in {path}")
    if len(accpos_lines) > 1:
        raise AnalysisError(f"Duplicate DF2_ACCPOS lines ({len(accpos_lines)}) in {path}")
    if len(rejhist_lines) > 1:
        raise AnalysisError(f"Duplicate DF2_REJHIST lines ({len(rejhist_lines)}) in {path}")

    sctx = f"{path}:DF2_SUMMARY"
    skv = _parse_kv_line(summary_lines[0], "DF2_SUMMARY ")
    for key in REQUIRED_SUMMARY_KEYS:
        if key not in skv:
            raise AnalysisError(f"Missing required field {key!r} in {sctx}")

    status = skv["status"]
    if status not in VALID_STATUSES:
        raise AnalysisError(f"Invalid status {status!r} in {sctx} (expected PASS|FAIL|UNTESTED)")

    n_prompt = _req_int(skv, "n", sctx, min_val=0)
    req = _req_int(skv, "req", sctx, min_val=0)
    visible = _req_int(skv, "visible", sctx, min_val=0)
    gen_steps = _req_int(skv, "gen_steps", sctx, min_val=0)
    rounds = _req_int(skv, "rounds", sctx, min_val=1)
    proposed = _req_int(skv, "proposed", sctx, min_val=0)
    evaluated = _req_int(skv, "evaluated", sctx, min_val=0)
    accepted_draft = _req_int(skv, "accepted_draft", sctx, min_val=0)
    discarded = _req_int(skv, "discarded", sctx, min_val=0)
    nonfinite = _req_int(skv, "nonfinite", sctx, min_val=0)
    gold_mis = _req_int(skv, "gold_mis", sctx, min_val=-1)
    gold_first = _req_int(skv, "gold_first", sctx, min_val=-1)

    verify_ms = _req_float(skv, "verify_ms", sctx)
    draft_ms = _req_float(skv, "draft_ms", sctx)
    argmax_ms = _req_float(skv, "argmax_ms", sctx)
    inject_ms = _req_float(skv, "inject_ms", sctx)
    decode_ms = _req_float(skv, "decode_ms", sctx)
    reported_E = _req_float(skv, "E", sctx)
    reported_T_ms = _req_float(skv, "T_ms", sctx)
    reported_decode_tps = _req_float(skv, "decode_tps", sctx)

    # Check consistency between sums and reported averages.
    E = gen_steps / rounds
    T_ms = decode_ms / rounds
    V_ms = verify_ms / rounds
    decode_tps = (gen_steps * 1000.0 / decode_ms) if decode_ms > 0.0 else 0.0

    if abs(E - reported_E) > 0.01:
        raise AnalysisError(
            f"Inconsistent E in {sctx}: gen_steps/rounds={E:.4f} vs reported E={reported_E:.4f}"
        )
    if abs(T_ms - reported_T_ms) > 0.25:
        raise AnalysisError(
            f"Inconsistent T_ms in {sctx}: decode_ms/rounds={T_ms:.3f} vs reported T_ms={reported_T_ms:.3f}"
        )
    if decode_ms > 0.0 and abs(decode_tps - reported_decode_tps) > 0.1:
        raise AnalysisError(
            f"Inconsistent decode_tps in {sctx}: computed={decode_tps:.3f} vs reported={reported_decode_tps:.3f}"
        )

    warnings: List[str] = []
    prompt_hash: Optional[str] = None
    width_b: Optional[int] = None
    max_draft: Optional[int] = None

    if meta_lines:
        mctx = f"{path}:DF2_META"
        mkv = _parse_kv_line(meta_lines[0], "DF2_META ")
        prompt_hash = mkv.get("prompt_hash")
        if "width" in mkv:
            width_b = _req_int(mkv, "width", mctx, min_val=1)
        if "max_draft" in mkv:
            max_draft = _req_int(mkv, "max_draft", mctx, min_val=0)
        if width_b is not None and max_draft is not None and width_b != max_draft + 1:
            raise AnalysisError(
                f"Mismatched width ({width_b}) and max_draft ({max_draft}) in {mctx}"
            )
        if "n" in mkv:
            meta_n = _req_int(mkv, "n", mctx, min_val=0)
            if meta_n != n_prompt:
                raise AnalysisError(f"Mismatched n between DF2_META ({meta_n}) and DF2_SUMMARY ({n_prompt}) in {path}")
        if "count" in mkv:
            meta_count = _req_int(mkv, "count", mctx, min_val=0)
            if meta_count != req:
                raise AnalysisError(
                    f"Mismatched count/req between DF2_META ({meta_count}) and DF2_SUMMARY ({req}) in {path}"
                )

    if expected_prompt_hash is not None:
        if prompt_hash is None:
            raise AnalysisError(f"Missing prompt_hash in {path}; expected {expected_prompt_hash!r}")
        if prompt_hash != expected_prompt_hash:
            raise AnalysisError(
                f"Prompt hash mismatch in {path}: got {prompt_hash!r}, expected {expected_prompt_hash!r}"
            )

    accpos: Dict[str, float] = {}
    if accpos_lines:
        actx = f"{path}:DF2_ACCPOS"
        akv = _parse_kv_line(accpos_lines[0], "DF2_ACCPOS ")
        prev_val: Optional[float] = None
        for k, raw_v in akv.items():
            if not k.startswith("p") or not k[1:].isdigit():
                raise AnalysisError(f"Malformed key {k!r} in {actx}")
            v = _req_float(akv, k, actx)
            if v > 1.0:
                raise AnalysisError(f"DF2_ACCPOS value {k}={v} exceeds 1.0 in {actx}")
            if prev_val is not None and v > prev_val + 1e-6:
                warnings.append(f"Non-monotonic DF2_ACCPOS at {k}={v:.3f} (prev {prev_val:.3f})")
            prev_val = v
            accpos[k] = v
        if max_draft is not None and len(accpos) != max_draft:
            warnings.append(f"DF2_ACCPOS has {len(accpos)} entries but max_draft={max_draft}")

    rejhist: Dict[str, int] = {}
    if rejhist_lines:
        rctx = f"{path}:DF2_REJHIST"
        rkv = _parse_kv_line(rejhist_lines[0], "DF2_REJHIST ")
        for k in rkv:
            if not k.startswith("a") or not k[1:].isdigit():
                raise AnalysisError(f"Malformed key {k!r} in {rctx}")
            rejhist[k] = _req_int(rkv, k, rctx, min_val=0)
        if sum(rejhist.values()) != rounds:
            warnings.append(
                f"DF2_REJHIST sum ({sum(rejhist.values())}) != rounds ({rounds})"
            )

    # Qualification checks.
    if status == "PASS" and (
        nonfinite > 0
        or gold_mis != 0
        or gold_first != -1
        or evaluated != proposed + rounds
    ):
        raise AnalysisError(
            f"Contradictory PASS status in {path}: "
            f"nonfinite={nonfinite}, gold_mis={gold_mis}, gold_first={gold_first}, "
            f"evaluated={evaluated}, proposed+rounds={proposed + rounds}"
        )

    qualified = (
        status == "PASS"
        and nonfinite == 0
        and gold_mis == 0
        and gold_first == -1
        and evaluated == proposed + rounds
    )
    if not qualified:
        if not allow_diagnostic:
            raise AnalysisError(
                f"Refusing non-qualified log {path} (status={status}, nonfinite={nonfinite}, gold_mis={gold_mis}); "
                f"pass --diagnostic to inspect as non-qualified diagnostic only"
            )
        qualification_note = f"NON-QUALIFIED DIAGNOSTIC (status={status})"
        if gold_first >= 0:
            qualification_note += f", gold_first={gold_first}, gold_mis={gold_mis}"
    else:
        qualification_note = "QUALIFIED PASS"

    deficits_ms = {tps: T_ms - (1000.0 / tps) * E for tps in TPS_TARGETS}
    verifier_over_budget: Dict[int, Optional[bool]] = {
        tps: (V_ms > (1000.0 / tps) * width_b) if width_b is not None else None
        for tps in TPS_TARGETS
    }

    return GuardLogReport(
        path=str(path),
        status=status,
        qualified=qualified,
        qualification_note=qualification_note,
        prompt_hash=prompt_hash,
        width_b=width_b,
        max_draft=max_draft,
        n_prompt=n_prompt,
        req=req,
        visible=visible,
        gen_steps=gen_steps,
        stop=skv["stop"],
        rounds=rounds,
        verify_ms=verify_ms,
        draft_ms=draft_ms,
        argmax_ms=argmax_ms,
        inject_ms=inject_ms,
        decode_ms=decode_ms,
        V_ms=V_ms,
        E=E,
        T_ms=T_ms,
        decode_tps=decode_tps,
        reported_E=reported_E,
        reported_T_ms=reported_T_ms,
        reported_decode_tps=reported_decode_tps,
        deficits_ms=deficits_ms,
        verifier_over_budget=verifier_over_budget,
        nonfinite=nonfinite,
        gold_mis=gold_mis,
        gold_first=gold_first,
        proposed=proposed,
        evaluated=evaluated,
        accepted_draft=accepted_draft,
        discarded=discarded,
        accpos=accpos,
        rejhist=rejhist,
        warnings=warnings,
    )


@dataclass(frozen=True)
class ActionRow:
    prefix_id: int
    width: int
    emitted: int
    cost_ms: float
    exact_match: bool
    status: str
    state_key: str
    prompt_hash: Optional[str]
    switch_cost_ms: Optional[float]
    catchup_ms: float
    rollback_ms: float


@dataclass
class HindsightResult:
    csv_path: str
    qualified: bool
    qualification_note: str
    prompt_hash: Optional[str]
    state_key: str
    start_prefix: int
    target_end: int
    total_rows: int
    eligible_exact_rows: int
    excluded_non_exact_rows: int
    excluded_status_rows: int
    total_cost_ms: float
    rounds: int
    E: float
    T_ms: float
    tps: float
    deficits_ms: Dict[int, float]
    switch_cost_default_ms: float
    total_switch_ms: float
    total_catchup_ms: float
    total_rollback_ms: float
    omitted_cost_note: str
    schedule: List[Dict[str, object]]


def parse_action_csv(
    path: Path,
    *,
    allow_diagnostic: bool = False,
    expected_prompt_hash: Optional[str] = None,
    state_key_filter: Optional[str] = None,
) -> Tuple[List[ActionRow], Optional[str], bool]:
    """Parse and validate a matched per-prefix action CSV."""
    if not path.exists() or not path.is_file():
        raise AnalysisError(f"Action CSV not found: {path}")
    try:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                raise AnalysisError(f"Empty action CSV (no header): {path}")
            missing_cols = [c for c in REQUIRED_ACTION_CSV_COLS if c not in reader.fieldnames]
            if missing_cols:
                raise AnalysisError(
                    f"Missing required column(s) {missing_cols} in {path}"
                )
            raw_rows = list(reader)
    except OSError as exc:
        raise AnalysisError(f"Cannot read action CSV {path}: {exc}") from exc

    if not raw_rows:
        raise AnalysisError(f"Action CSV contains no data rows: {path}")

    rows: List[ActionRow] = []
    seen_keys = set()
    file_prompt_hash: Optional[str] = None
    any_non_pass = False

    for idx, r in enumerate(raw_rows, start=2):
        rctx = f"{path}:row{idx}"
        prefix_id = _req_int(r, "prefix_id", rctx, min_val=0)
        width = _req_int(r, "width", rctx, min_val=1)
        emitted = _req_int(r, "emitted", rctx, min_val=1)
        cost_ms = _req_float(r, "cost_ms", rctx)
        exact_match = _parse_bool(r["exact_match"], f"{rctx}:exact_match")
        status = (r["status"] or "").strip()
        if status not in VALID_STATUSES:
            raise AnalysisError(f"Invalid status {status!r} in {rctx} (expected PASS|FAIL|UNTESTED)")
        if status != "PASS":
            any_non_pass = True
            if not allow_diagnostic:
                raise AnalysisError(
                    f"Refusing non-PASS row (status={status}) in {rctx}; "
                    f"pass --diagnostic to inspect with non-PASS rows excluded"
                )

        state_key = (r.get("state_key") or "").strip() or "canonical"
        if state_key_filter is not None and state_key != state_key_filter:
            continue

        row_hash = (r.get("prompt_hash") or "").strip() or None
        if row_hash is not None:
            if file_prompt_hash is None:
                file_prompt_hash = row_hash
            elif row_hash != file_prompt_hash:
                raise AnalysisError(
                    f"Mismatched prompt_hash in {rctx}: {row_hash!r} vs {file_prompt_hash!r}"
                )

        switch_raw = (r.get("switch_cost_ms") or "").strip()
        switch_cost_ms: Optional[float] = None
        if switch_raw != "":
            switch_cost_ms = _req_float({"switch_cost_ms": switch_raw}, "switch_cost_ms", rctx)

        catchup_raw = (r.get("catchup_ms") or "").strip()
        catchup_ms = (
            _req_float({"catchup_ms": catchup_raw}, "catchup_ms", rctx)
            if catchup_raw != ""
            else 0.0
        )
        rollback_raw = (r.get("rollback_ms") or "").strip()
        rollback_ms = (
            _req_float({"rollback_ms": rollback_raw}, "rollback_ms", rctx)
            if rollback_raw != ""
            else 0.0
        )

        dup_key = (prefix_id, state_key, width, emitted)
        if dup_key in seen_keys:
            raise AnalysisError(f"Duplicate action key {dup_key} in {rctx}")
        seen_keys.add(dup_key)

        rows.append(
            ActionRow(
                prefix_id=prefix_id,
                width=width,
                emitted=emitted,
                cost_ms=cost_ms,
                exact_match=exact_match,
                status=status,
                state_key=state_key,
                prompt_hash=row_hash,
                switch_cost_ms=switch_cost_ms,
                catchup_ms=catchup_ms,
                rollback_ms=rollback_ms,
            )
        )

    if not rows:
        raise AnalysisError(f"No rows remain after state_key filtering in {path}")

    if expected_prompt_hash is not None:
        if file_prompt_hash is None:
            raise AnalysisError(
                f"Action CSV {path} lacks prompt_hash column/values; expected {expected_prompt_hash!r}"
            )
        if file_prompt_hash != expected_prompt_hash:
            raise AnalysisError(
                f"Prompt hash mismatch in {path}: got {file_prompt_hash!r}, expected {expected_prompt_hash!r}"
            )

    state_keys = {r.state_key for r in rows}
    if len(state_keys) > 1:
        raise AnalysisError(
            f"Multiple state_key values {sorted(state_keys)} in {path}; pass --state-key to select one"
        )

    return rows, file_prompt_hash, (not any_non_pass)


def solve_hindsight_dp(
    csv_path: Path,
    rows: Sequence[ActionRow],
    *,
    file_prompt_hash: Optional[str],
    all_pass: bool,
    switch_cost_default_ms: float = 0.0,
    start_prefix: int = 0,
    target_end: Optional[int] = None,
) -> HindsightResult:
    """Solve minimum-cost schedule over valid exact PASS prefix actions only."""
    if not math.isfinite(switch_cost_default_ms) or switch_cost_default_ms < 0.0:
        raise AnalysisError(f"Invalid --switch-cost-ms={switch_cost_default_ms}")

    eligible: List[ActionRow] = []
    excluded_non_exact = 0
    excluded_status = 0
    for r in rows:
        if r.status != "PASS":
            excluded_status += 1
            continue
        if not r.exact_match:
            excluded_non_exact += 1
            continue
        eligible.append(r)

    if not eligible:
        raise AnalysisError(
            f"No eligible valid exact PASS actions in {csv_path} "
            f"(excluded_non_exact={excluded_non_exact}, excluded_status={excluded_status})"
        )

    inferred_end = max(r.prefix_id + r.emitted for r in eligible)
    end_pos = inferred_end if target_end is None else target_end
    if end_pos <= start_prefix:
        raise AnalysisError(f"target_end ({end_pos}) must be > start_prefix ({start_prefix})")

    by_prefix: Dict[int, List[ActionRow]] = {}
    for r in eligible:
        if r.prefix_id < start_prefix or r.prefix_id >= end_pos:
            continue
        if r.prefix_id + r.emitted > end_pos:
            continue
        by_prefix.setdefault(r.prefix_id, []).append(r)

    # Backward DP over state (prefix_id, prev_width).
    # prev_width=None represents the start of the continuation (no prior width).
    memo: Dict[Tuple[int, Optional[int]], Tuple[float, Optional[ActionRow], float]] = {}

    def best(pos: int, prev_width: Optional[int]) -> float:
        if pos == end_pos:
            return 0.0
        key = (pos, prev_width)
        if key in memo:
            return memo[key][0]
        best_cost = math.inf
        best_act: Optional[ActionRow] = None
        best_sw = 0.0
        for act in by_prefix.get(pos, ()):
            if act.switch_cost_ms is not None:
                sw = act.switch_cost_ms
            elif prev_width is not None and prev_width != act.width:
                sw = switch_cost_default_ms
            else:
                sw = 0.0
            step = act.cost_ms + sw + act.catchup_ms + act.rollback_ms
            rem = best(pos + act.emitted, act.width)
            total = step + rem
            if total < best_cost:
                best_cost = total
                best_act = act
                best_sw = sw
        memo[key] = (best_cost, best_act, best_sw)
        return best_cost

    # Evaluate bottom-up safely for long sequences, falling back from end_pos down to start_prefix.
    widths_seen = sorted({r.width for r in eligible})
    for pos in range(end_pos - 1, start_prefix - 1, -1):
        if pos not in by_prefix:
            continue
        prev_candidates: List[Optional[int]] = [None] + widths_seen if pos == start_prefix else widths_seen
        for pw in prev_candidates:
            best(pos, pw)

    total_cost = best(start_prefix, None)
    if not math.isfinite(total_cost):
        raise AnalysisError(
            f"Target prefix {end_pos} is unreachable from {start_prefix} using valid exact PASS actions in {csv_path}"
        )

    schedule: List[Dict[str, object]] = []
    pos = start_prefix
    pw: Optional[int] = None
    total_switch = 0.0
    total_catchup = 0.0
    total_rollback = 0.0
    while pos < end_pos:
        _, act, sw = memo[(pos, pw)]
        if act is None:
            raise AnalysisError(f"Broken DP backpointer at prefix_id={pos}")
        total_switch += sw
        total_catchup += act.catchup_ms
        total_rollback += act.rollback_ms
        schedule.append(
            {
                "prefix_id": act.prefix_id,
                "next_prefix_id": act.prefix_id + act.emitted,
                "width": act.width,
                "emitted": act.emitted,
                "cost_ms": act.cost_ms,
                "switch_ms": sw,
                "catchup_ms": act.catchup_ms,
                "rollback_ms": act.rollback_ms,
            }
        )
        pos += act.emitted
        pw = act.width

    rounds = len(schedule)
    tokens = end_pos - start_prefix
    E = tokens / rounds
    T_ms = total_cost / rounds
    tps = (tokens * 1000.0 / total_cost) if total_cost > 0.0 else 0.0
    deficits_ms = {t: T_ms - (1000.0 / t) * E for t in TPS_TARGETS}

    has_explicit_sw = any(r.switch_cost_ms is not None for r in eligible)
    has_catchup = any(r.catchup_ms > 0.0 for r in eligible)
    has_rollback = any(r.rollback_ms > 0.0 for r in eligible)
    omitted: List[str] = []
    if switch_cost_default_ms == 0.0 and not has_explicit_sw:
        omitted.append("width-switch")
    if not has_catchup:
        omitted.append("draft catch-up")
    if not has_rollback:
        omitted.append("rollback")
    omitted_note = (
        f"omitted/zero costs: {', '.join(omitted)}"
        if omitted
        else "all optional cost columns provided"
    )

    state_key = eligible[0].state_key
    qual_note = "QUALIFIED EXACT PASS DP" if all_pass else "DIAGNOSTIC (file contained non-PASS rows; excluded from DP)"
    return HindsightResult(
        csv_path=str(csv_path),
        qualified=all_pass,
        qualification_note=qual_note,
        prompt_hash=file_prompt_hash,
        state_key=state_key,
        start_prefix=start_prefix,
        target_end=end_pos,
        total_rows=len(rows),
        eligible_exact_rows=len(eligible),
        excluded_non_exact_rows=excluded_non_exact,
        excluded_status_rows=excluded_status,
        total_cost_ms=total_cost,
        rounds=rounds,
        E=E,
        T_ms=T_ms,
        tps=tps,
        deficits_ms=deficits_ms,
        switch_cost_default_ms=switch_cost_default_ms,
        total_switch_ms=total_switch,
        total_catchup_ms=total_catchup,
        total_rollback_ms=total_rollback,
        omitted_cost_note=omitted_note,
        schedule=schedule,
    )


def _fmt_report(
    logs: Sequence[GuardLogReport],
    serial: Optional[GuardLogReport],
    hindsight: Optional[HindsightResult],
) -> str:
    lines: List[str] = []
    if serial is not None:
        lines.append(
            f"[SERIAL] {serial.path} | {serial.qualification_note} | "
            f"prompt={serial.prompt_hash or '-'} | "
            f"ms/tok={1000.0 / serial.decode_tps if serial.decode_tps > 0 else math.inf:.2f} "
            f"({serial.decode_tps:.2f} TPS)"
        )
    for r in logs:
        b_str = str(r.width_b) if r.width_b is not None else "?"
        lines.append(f"[{r.qualification_note}] {r.path}")
        lines.append(
            f"  prompt={r.prompt_hash or '-'} B={b_str} rounds={r.rounds} "
            f"gen_steps={r.gen_steps} stop={r.stop}"
        )
        lines.append(
            f"  V={r.V_ms:.2f} ms/rd  E={r.E:.3f} tok/rd  T={r.T_ms:.2f} ms/rd  "
            f"TPS={r.decode_tps:.2f}"
        )
        d15, d30, d40 = r.deficits_ms[15], r.deficits_ms[30], r.deficits_ms[40]
        lines.append(
            f"  deficit(ms/rd): 15TPS={d15:+.2f}  30TPS={d30:+.2f}  40TPS={d40:+.2f}"
        )
        if r.width_b is not None:
            vflags = [
                f"{t}TPS:{'OVER' if r.verifier_over_budget[t] else 'OK'}({r.V_ms:.1f}/{1000.0 / t * r.width_b:.1f})"
                for t in TPS_TARGETS
            ]
            lines.append(f"  verifier_ceiling(V<=budget*B): {'  '.join(vflags)}")
        if r.serial_saving_ms_per_round is not None:
            lines.append(
                f"  saving_vs_serial: {r.serial_saving_ms_per_round:+.2f} ms/rd"
            )
        if r.accpos:
            acc_str = " ".join(f"{k}={v:.3f}" for k, v in r.accpos.items())
            lines.append(f"  ACCPOS: {acc_str}")
        if r.rejhist:
            rej_str = " ".join(f"{k}={v}" for k, v in r.rejhist.items())
            lines.append(f"  REJHIST: {rej_str}")
        for w in r.warnings:
            lines.append(f"  WARN: {w}")

    if hindsight is not None:
        lines.append(f"[HINDSIGHT DP | {hindsight.qualification_note}] {hindsight.csv_path}")
        lines.append(
            f"  prompt={hindsight.prompt_hash or '-'} state_key={hindsight.state_key} "
            f"prefixes={hindsight.start_prefix}->{hindsight.target_end} "
            f"eligible={hindsight.eligible_exact_rows}/{hindsight.total_rows} "
            f"(excl_non_exact={hindsight.excluded_non_exact_rows}, excl_status={hindsight.excluded_status_rows})"
        )
        lines.append(
            f"  total={hindsight.total_cost_ms:.2f} ms  rounds={hindsight.rounds}  "
            f"E={hindsight.E:.3f}  T={hindsight.T_ms:.2f} ms/rd  TPS={hindsight.tps:.2f}"
        )
        lines.append(
            f"  deficit(ms/rd): 15TPS={hindsight.deficits_ms[15]:+.2f}  "
            f"30TPS={hindsight.deficits_ms[30]:+.2f}  "
            f"40TPS={hindsight.deficits_ms[40]:+.2f}"
        )
        lines.append(
            f"  overheads(ms): switch={hindsight.total_switch_ms:.2f} "
            f"catchup={hindsight.total_catchup_ms:.2f} "
            f"rollback={hindsight.total_rollback_ms:.2f} ({hindsight.omitted_cost_note})"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Offline §2A analyzer for p1 guard logs and per-prefix action CSVs."
    )
    p.add_argument(
        "--log",
        action="append",
        default=[],
        help="Path to a p1 guard *.output.log file (repeatable).",
    )
    p.add_argument(
        "--serial-log",
        default=None,
        help="Optional serial baseline *.output.log for saving_vs_serial and prompt_hash check.",
    )
    p.add_argument(
        "--actions-csv",
        default=None,
        help="Optional matched per-prefix action CSV for optimistic hindsight DP.",
    )
    p.add_argument(
        "--prompt-hash",
        default=None,
        help="Expected prompt_hash to enforce across all inputs.",
    )
    p.add_argument(
        "--state-key",
        default=None,
        help="Optional state_key filter when action CSV contains multiple path states.",
    )
    p.add_argument(
        "--start-prefix",
        type=int,
        default=0,
        help="Start prefix index for hindsight DP (default: 0).",
    )
    p.add_argument(
        "--target-end",
        type=int,
        default=None,
        help="End prefix index for hindsight DP (default: max prefix_id+emitted).",
    )
    p.add_argument(
        "--switch-cost-ms",
        type=float,
        default=0.0,
        help="Optional default cost (ms) charged when changing width between consecutive rounds.",
    )
    p.add_argument(
        "--diagnostic",
        action="store_true",
        help="Allow inspecting FAIL/UNTESTED inputs explicitly labeled non-qualified diagnostic.",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.log and not args.serial_log and not args.actions_csv:
        parser.error("Provide at least one of --log, --serial-log, or --actions-csv")

    try:
        expected_hash = args.prompt_hash
        serial_report: Optional[GuardLogReport] = None
        if args.serial_log:
            serial_report = parse_guard_log(
                Path(args.serial_log),
                allow_diagnostic=args.diagnostic,
                expected_prompt_hash=expected_hash,
            )
            if expected_hash is None and serial_report.prompt_hash is not None:
                expected_hash = serial_report.prompt_hash

        log_reports: List[GuardLogReport] = []
        for lp in args.log:
            rep = parse_guard_log(
                Path(lp),
                allow_diagnostic=args.diagnostic,
                expected_prompt_hash=expected_hash,
            )
            if serial_report is not None and serial_report.decode_tps > 0.0:
                serial_ms_per_tok = serial_report.decode_ms / serial_report.gen_steps
                rep.serial_saving_ms_per_round = serial_ms_per_tok * rep.E - rep.T_ms
            log_reports.append(rep)

        hindsight: Optional[HindsightResult] = None
        if args.actions_csv:
            csv_path = Path(args.actions_csv)
            rows, csv_hash, all_pass = parse_action_csv(
                csv_path,
                allow_diagnostic=args.diagnostic,
                expected_prompt_hash=expected_hash,
                state_key_filter=args.state_key,
            )
            hindsight = solve_hindsight_dp(
                csv_path,
                rows,
                file_prompt_hash=csv_hash,
                all_pass=all_pass,
                switch_cost_default_ms=args.switch_cost_ms,
                start_prefix=args.start_prefix,
                target_end=args.target_end,
            )
    except AnalysisError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        payload = {
            "diagnostic_mode": bool(args.diagnostic),
            "serial": serial_report.__dict__ if serial_report else None,
            "logs": [r.__dict__ for r in log_reports],
            "hindsight": hindsight.__dict__ if hindsight else None,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(_fmt_report(log_reports, serial_report, hindsight))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
