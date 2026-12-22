# Slingshot §2A Offline Analysis CLI

Lightweight Python standard-library tool (`slingshot_lab/analysis/s2a_analyze.py`) implementing the offline metrics and optimistic hindsight DP from §2A of `PROJECT_INTER_DIMENSIONAL_SLINGSHOT.md`.

## Usage

```bash
# Qualified mode (default): rejects FAIL/UNTESTED, mismatched hashes, or malformed inputs
python3 -m slingshot_lab.analysis.s2a_analyze \
  --serial-log path/to/serial.output.log \
  --log path/to/cand_b4.output.log \
  --actions-csv path/to/actions.csv \
  --switch-cost-ms 5.0

# Diagnostic mode: inspect FAIL/UNTESTED logs explicitly labeled NON-QUALIFIED DIAGNOSTIC
python3 -m slingshot_lab.analysis.s2a_analyze --diagnostic \
  --log /home/mdhaarith/.cache/q4xe/p1/guard_s7/ord1_serial_100.output.log \
  --log /home/mdhaarith/.cache/q4xe/p1/guard_s7/ord1_attn_b4_100.output.log \
  --log /home/mdhaarith/.cache/q4xe/p1/guard_s7/ord1_attn_b8_100.output.log
```

Add `--json` for machine-readable output.

## Per-Prefix Action CSV Schema

Required columns:

| Column | Type | Meaning |
|---|---|---|
| `prefix_id` | int (`>= 0`) | Starting step index in the complete greedy continuation |
| `width` | int (`>= 1`) | Speculative width `B` (includes pending token) |
| `emitted` | int (`>= 1`) | Visible tokens emitted; transitions `prefix_id -> prefix_id + emitted` |
| `cost_ms` | float (`>= 0`) | Measured live wall cost for this action |
| `exact_match` | `0`/`1`/`true`/`false` | Whether this action matches the exact trusted prefix |
| `status` | `PASS`/`FAIL`/`UNTESTED` | Validation status of the measurement |

Optional columns:

| Column | Type | Default | Meaning |
|---|---|---|---|
| `state_key` | string | `canonical` | Path-state key; mixed keys require `--state-key` |
| `prompt_hash` | string | none | Must be uniform across rows and match `--prompt-hash`/log |
| `switch_cost_ms` | float (`>= 0`) | CLI `--switch-cost-ms` on width change | Explicit width-switch cost |
| `catchup_ms` | float (`>= 0`) | `0.0` | Draft catch-up cost |
| `rollback_ms` | float (`>= 0`) | `0.0` | Rollback cost |

## Guarantees & Exit Codes

- `V`, `E`, `T`, and `TPS` are computed from run sums (`verify_ms/rounds`, `gen_steps/rounds`, `decode_ms/rounds`, `gen_steps*1000/decode_ms`), not per-round averages.
- Reports deficits `T - (1000/target)*E` for `15`, `30`, and `40` TPS, plus the verifier ceiling check `V <= (1000/target)*B` when `B` is present.
- Hindsight DP considers **only** `exact_match=1` and `status=PASS` actions and explicitly notes any omitted/zero optional costs.
- Exit `0`: success. Exit `2`: missing, malformed, mismatched, unreachable, or non-qualified input without `--diagnostic`.

## Tests

```bash
python3 -m unittest slingshot_lab/analysis/test_s2a_analyze.py -v
```
