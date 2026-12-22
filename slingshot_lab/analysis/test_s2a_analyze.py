"""Synthetic unit tests for slingshot_lab.analysis.s2a_analyze."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from slingshot_lab.analysis import s2a_analyze as mod


def _make_log(
    *,
    status: str = "PASS",
    prompt_hash: str = "abc123",
    width: int = 4,
    gen_steps: int = 120,
    rounds: int = 40,
    verify_ms: float = 2000.0,
    decode_ms: float = 3000.0,
    nonfinite: int = 0,
    gold_mis: int = 0,
    gold_first: int = -1,
    accpos: str = "p1=0.800 p2=0.600 p3=0.400",
    rejhist: str = "a0=8 a1=8 a2=8 a3=16",
    noisy_flags: bool = False,
) -> str:
    E = gen_steps / rounds
    T_ms = decode_ms / rounds
    tps = (gen_steps * 1000.0) / decode_ms
    max_draft = width - 1
    flags = "DEEP_FA_FP32=1init: DFlash noise" if noisy_flags else "DEEP_FA_FP32=1"
    lines = [
        f"DF2_META n=28 count=121 max_draft={max_draft} width={width} ctx=4096 prompt_hash={prompt_hash}",
        f"DF2_FLAGS {flags}",
        (
            f"DF2_SUMMARY status={status} n=28 req=121 visible=121 gen_steps={gen_steps} stop=length "
            f"rounds={rounds} E={E:.3f} T_ms={T_ms:.2f} deficit_40tps_ms={T_ms - 25.0 * E:.2f} "
            f"proposed={rounds * max_draft} evaluated={rounds * width} accepted_draft=80 discarded=40 "
            f"nonfinite={nonfinite} draft_ms=800.0 verify_ms={verify_ms:.1f} argmax_ms=100.0 "
            f"inject_ms=100.0 decode_ms={decode_ms:.1f} decode_tps={tps:.2f} "
            f"gold_mis={gold_mis} gold_first={gold_first}"
        ),
    ]
    if accpos:
        lines.append(f"DF2_ACCPOS {accpos}")
    if rejhist:
        lines.append(f"DF2_REJHIST {rejhist}")
    return "\n".join(lines) + "\n"


class GuardLogTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _write(self, name: str, content: str) -> Path:
        p = self.dir / name
        p.write_text(content, encoding="utf-8")
        return p

    def test_valid_pass_log_and_deficits(self) -> None:
        # E=3.0, T=75.0 ms -> exact 40.0 TPS
        p = self._write("pass.log", _make_log(noisy_flags=True))
        rep = mod.parse_guard_log(p)
        self.assertTrue(rep.qualified)
        self.assertEqual(rep.status, "PASS")
        self.assertAlmostEqual(rep.V_ms, 50.0, places=3)
        self.assertAlmostEqual(rep.E, 3.0, places=3)
        self.assertAlmostEqual(rep.T_ms, 75.0, places=3)
        self.assertAlmostEqual(rep.decode_tps, 40.0, places=2)
        self.assertAlmostEqual(rep.deficits_ms[40], 0.0, places=2)
        self.assertAlmostEqual(rep.deficits_ms[30], 75.0 - 100.0, places=2)
        self.assertAlmostEqual(rep.deficits_ms[15], 75.0 - 200.0, places=2)
        self.assertFalse(rep.verifier_over_budget[40])
        self.assertEqual(rep.accpos["p1"], 0.8)

    def test_rejects_fail_and_untested_without_diagnostic(self) -> None:
        pf = self._write("fail.log", _make_log(status="FAIL", gold_mis=10, gold_first=5))
        pu = self._write("untested.log", _make_log(status="UNTESTED", gold_mis=-1, gold_first=-1))
        with self.assertRaises(mod.AnalysisError):
            mod.parse_guard_log(pf)
        with self.assertRaises(mod.AnalysisError):
            mod.parse_guard_log(pu)

        rf = mod.parse_guard_log(pf, allow_diagnostic=True)
        self.assertFalse(rf.qualified)
        self.assertIn("NON-QUALIFIED DIAGNOSTIC", rf.qualification_note)

    def test_rejects_missing_duplicate_and_malformed(self) -> None:
        with self.assertRaises(mod.AnalysisError):
            mod.parse_guard_log(self.dir / "missing.log")

        p_no_sum = self._write("nosum.log", "DF2_META n=28 count=10\n")
        with self.assertRaises(mod.AnalysisError):
            mod.parse_guard_log(p_no_sum)

        text = _make_log()
        p_dup = self._write("dup.log", text + text.splitlines()[2] + "\n")
        with self.assertRaises(mod.AnalysisError):
            mod.parse_guard_log(p_dup)

        p_bad_t = self._write("badt.log", _make_log().replace("T_ms=75.00", "T_ms=99.00"))
        with self.assertRaises(mod.AnalysisError):
            mod.parse_guard_log(p_bad_t)

        p_contra = self._write("contra.log", _make_log(status="PASS", gold_mis=3))
        with self.assertRaises(mod.AnalysisError):
            mod.parse_guard_log(p_contra)

        p_contra_neg_mis = self._write("contra_neg_mis.log", _make_log(status="PASS", gold_mis=-1))
        with self.assertRaises(mod.AnalysisError):
            mod.parse_guard_log(p_contra_neg_mis)

        p_contra_first = self._write("contra_first.log", _make_log(status="PASS", gold_first=0))
        with self.assertRaises(mod.AnalysisError):
            mod.parse_guard_log(p_contra_first)

        p_contra_nf = self._write("contra_nf.log", _make_log(status="PASS", nonfinite=1))
        with self.assertRaises(mod.AnalysisError):
            mod.parse_guard_log(p_contra_nf)

        p_contra_eval = self._write(
            "contra_eval.log",
            _make_log(status="PASS").replace("evaluated=160", "evaluated=159"),
        )
        with self.assertRaises(mod.AnalysisError):
            mod.parse_guard_log(p_contra_eval)

    def test_rejects_prompt_hash_mismatch_and_computes_saving(self) -> None:
        ps = self._write(
            "serial.log",
            _make_log(status="PASS", prompt_hash="h1", width=1, gen_steps=120, rounds=120, decode_ms=12000.0, verify_ms=11000.0, accpos="", rejhist=""),
        )
        pc = self._write("cand_ok.log", _make_log(status="PASS", prompt_hash="h1"))
        p_bad = self._write("cand_bad.log", _make_log(status="PASS", prompt_hash="h2"))

        rc = mod.main(["--serial-log", str(ps), "--log", str(pc), "--json"])
        self.assertEqual(rc, 0)

        rc_bad = mod.main(["--serial-log", str(ps), "--log", str(p_bad)])
        self.assertEqual(rc_bad, 2)


class HindsightDPTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _write_csv(self, name: str, text: str) -> Path:
        p = self.dir / name
        p.write_text(text, encoding="utf-8")
        return p

    def test_dp_excludes_non_exact_and_handles_switch_cost(self) -> None:
        csv_text = "\n".join([
            "prefix_id,width,emitted,cost_ms,exact_match,status,prompt_hash,catchup_ms,rollback_ms",
            # At 0: width=4 emits 2 for 30ms; width=1 emits 1 for 20ms; non-exact cheat costs 0.1ms!
            "0,4,2,30.0,1,PASS,h1,0,0",
            "0,1,1,20.0,1,PASS,h1,0,0",
            "0,8,4,0.1,0,PASS,h1,0,0",
            # At 1: width=1 emits 1 for 20ms
            "1,1,1,20.0,1,PASS,h1,0,0",
            # At 2: width=1 emits 2? No, emit 1 twice. Add width=2 emit 2 cheaper without switch.
            "2,1,1,20.0,1,PASS,h1,0,0",
            "3,1,1,20.0,1,PASS,h1,0,0",
            "2,2,2,35.0,1,PASS,h1,2.0,1.0",
        ]) + "\n"
        p = self._write_csv("actions.csv", csv_text)
        rows, ph, all_pass = mod.parse_action_csv(p, expected_prompt_hash="h1")
        self.assertTrue(all_pass)
        self.assertEqual(ph, "h1")

        # Without switch cost: 0->2 (w=4, 30ms) + 2->4 (w=2, 35+2+1=38ms) = 68ms
        res0 = mod.solve_hindsight_dp(p, rows, file_prompt_hash=ph, all_pass=all_pass, switch_cost_default_ms=0.0)
        self.assertAlmostEqual(res0.total_cost_ms, 68.0, places=3)
        self.assertEqual(res0.excluded_non_exact_rows, 1)
        self.assertEqual([s["width"] for s in res0.schedule], [4, 2])

        # With high switch cost (20ms): 0->2 (w=4, 30) + 2->4 (w=2, 38+20=58) = 88ms vs all w=1 (80ms)
        res_sw = mod.solve_hindsight_dp(p, rows, file_prompt_hash=ph, all_pass=all_pass, switch_cost_default_ms=20.0)
        self.assertAlmostEqual(res_sw.total_cost_ms, 80.0, places=3)
        self.assertEqual([s["width"] for s in res_sw.schedule], [1, 1, 1, 1])

    def test_dp_rejects_fail_rows_without_diagnostic(self) -> None:
        csv_text = "\n".join([
            "prefix_id,width,emitted,cost_ms,exact_match,status",
            "0,1,1,50.0,1,PASS",
            "1,1,1,50.0,1,FAIL",
        ]) + "\n"
        p = self._write_csv("bad_status.csv", csv_text)
        with self.assertRaises(mod.AnalysisError):
            mod.parse_action_csv(p)

        # In diagnostic mode, FAIL row is excluded -> prefix 2 is unreachable.
        rows, ph, all_pass = mod.parse_action_csv(p, allow_diagnostic=True)
        self.assertFalse(all_pass)
        res = mod.solve_hindsight_dp(p, rows, file_prompt_hash=ph, all_pass=all_pass)
        self.assertFalse(res.qualified)
        self.assertEqual(res.target_end, 1)
        with self.assertRaises(mod.AnalysisError):
            mod.solve_hindsight_dp(p, rows, file_prompt_hash=ph, all_pass=all_pass, target_end=2)

    def test_dp_rejects_missing_columns_and_duplicates_and_hash_mismatch(self) -> None:
        p_miss = self._write_csv("miss.csv", "prefix_id,width\n0,1\n")
        with self.assertRaises(mod.AnalysisError):
            mod.parse_action_csv(p_miss)

        p_dup = self._write_csv(
            "dup.csv",
            "prefix_id,width,emitted,cost_ms,exact_match,status\n0,1,1,10,1,PASS\n0,1,1,12,1,PASS\n",
        )
        with self.assertRaises(mod.AnalysisError):
            mod.parse_action_csv(p_dup)

        p_hash = self._write_csv(
            "hash.csv",
            "prefix_id,width,emitted,cost_ms,exact_match,status,prompt_hash\n0,1,1,10,1,PASS,h1\n1,1,1,10,1,PASS,h2\n",
        )
        with self.assertRaises(mod.AnalysisError):
            mod.parse_action_csv(p_hash)

    def test_cli_json_end_to_end(self) -> None:
        import io
        from contextlib import redirect_stdout

        csv_text = "\n".join([
            "prefix_id,width,emitted,cost_ms,exact_match,status,prompt_hash",
            "0,2,2,50.0,1,PASS,abc123",
        ]) + "\n"
        p_csv = self._write_csv("e2e.csv", csv_text)
        p_log = self.dir / "e2e.log"
        p_log.write_text(_make_log(status="PASS", prompt_hash="abc123"), encoding="utf-8")

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = mod.main(["--log", str(p_log), "--actions-csv", str(p_csv), "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["logs"][0]["qualified"])
        self.assertTrue(data["hindsight"]["qualified"])
        self.assertAlmostEqual(data["hindsight"]["tps"], 40.0, places=2)


if __name__ == "__main__":
    unittest.main()
