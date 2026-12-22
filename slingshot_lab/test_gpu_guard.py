#!/usr/bin/env python3
"""Offline synthetic, negative, and trace-replay tests for hardened gpu_guard.py."""
import json
import os
import signal
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_guard


def healthy_row(**overrides):
    row = {
        "pkg_c": 60, "fan_rpm": 3200, "gt_act": 800, "gt_cur": 800,
        "th_pl1": 0, "th_pl2": 0, "th_pl4": 0,
        "th_therm": 0, "th_prochot": 0, "th_status": 0,
        "mem_avail_mb": 12000, "swap_used_mb": 100,
        "pswpin_d": 0, "pswpout_d": 0,
        "pl1_uw": 19000000, "pl2_uw": 40000000,
        "cg_events": {"high": 0, "max": 0, "oom": 0, "oom_kill": 0},
        "psi_mem_some_avg10": 0.0,
    }
    row.update(overrides)
    return row


class TestLimitRejection(unittest.TestCase):
    def _parse(self, argv):
        return gpu_guard.build_parser().parse_args(argv)

    def test_defaults_accepted(self):
        self.assertIsNone(gpu_guard.validate_limits(self._parse(["--", "true"])))

    def test_nonfinite_limits(self):
        for option in ["--poll-s","--max-sec","--swap-mibs-limit"]:
            self.assertIsNotNone(gpu_guard.validate_limits(self._parse([option, "nan", "--", "true"])))

    def test_reject_allow_warm(self):
        err = gpu_guard.validate_limits(self._parse(["--allow-warm", "--", "true"]))
        self.assertIsNotNone(err)
        self.assertIn("allow-warm", err)

    def test_reject_relaxed_pkg_c(self):
        self.assertIsNotNone(gpu_guard.validate_limits(self._parse(["--max-pkg-c", "96", "--", "true"])))

    def test_reject_relaxed_start_c(self):
        self.assertIsNotNone(gpu_guard.validate_limits(self._parse(["--max-start-c", "85", "--", "true"])))

    def test_reject_disabled_therm_streak(self):
        self.assertIsNotNone(gpu_guard.validate_limits(self._parse(["--therm-streak-limit", "0", "--", "true"])))

    def test_reject_relaxed_therm_streak(self):
        self.assertIsNotNone(gpu_guard.validate_limits(self._parse(["--therm-streak-limit", "7", "--", "true"])))

    def test_reject_slow_poll(self):
        self.assertIsNotNone(gpu_guard.validate_limits(self._parse(["--poll-s", "1.0", "--", "true"])))

    def test_reject_low_mem_floor(self):
        self.assertIsNotNone(gpu_guard.validate_limits(self._parse(["--min-mem-mb", "512", "--", "true"])))

    def test_reject_relaxed_max_sec(self):
        self.assertIsNotNone(gpu_guard.validate_limits(self._parse(["--max-sec", "600", "--", "true"])))

    def test_reject_relaxed_swap_limit(self):
        self.assertIsNotNone(gpu_guard.validate_limits(self._parse(["--swap-mibs-limit", "32", "--", "true"])))
        self.assertIsNotNone(gpu_guard.validate_limits(self._parse(["--swap-streak-limit", "4", "--", "true"])))

    def test_cli_exits_2_on_relaxed_limit(self):
        rc = gpu_guard.main(["--max-pkg-c", "99", "--", "true"])
        self.assertEqual(rc, 2)


class TestEvaluatorFailClosed(unittest.TestCase):
    def test_supervisor_interrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            stop = Path(tmp) / "stop"
            with self.assertRaises(KeyboardInterrupt):
                with gpu_guard.supervised(["cat"],str(stop),"interrupt") as (proc, _):
                    raise KeyboardInterrupt()
            self.assertIsNotNone(proc.poll())
            self.assertEqual(json.loads(stop.read_text())["trip_reason"], "KeyboardInterrupt")

    def _is_pid_alive(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False

    def test_supervisor_kills_descendant_after_leader_exit(self):
        cmd = [sys.executable, "-c",
               "import subprocess, sys; p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
               "print(p.pid, flush=True)"]
        with tempfile.TemporaryDirectory() as tmp:
            stop = Path(tmp) / "stop"
            with gpu_guard.supervised(cmd, str(stop), "orphan") as (proc, out):
                child_pid = int(out.readline().strip())
                proc.wait(timeout=5)
            self.assertFalse(stop.exists())
            self.assertFalse(self._is_pid_alive(child_pid))

    def test_supervisor_kills_descendant_on_exception(self):
        cmd = [sys.executable, "-c",
               "import subprocess, sys, time; p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
               "print(p.pid, flush=True); time.sleep(30)"]
        with tempfile.TemporaryDirectory() as tmp:
            stop = Path(tmp) / "stop"
            with self.assertRaises(RuntimeError):
                with gpu_guard.supervised(cmd, str(stop), "exc") as (proc, out):
                    child_pid = int(out.readline().strip())
                    raise RuntimeError("boom")
            self.assertIsNotNone(proc.poll())
            self.assertFalse(self._is_pid_alive(child_pid))
            self.assertEqual(json.loads(stop.read_text())["trip_reason"], "RuntimeError")

    def test_supervisor_sigterm_kills_descendant_and_restores_handlers(self):
        cmd = [sys.executable, "-c",
               "import subprocess, sys, time; p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
               "print(p.pid, flush=True); time.sleep(30)"]
        orig_term = signal.getsignal(signal.SIGTERM)
        orig_hup = signal.getsignal(signal.SIGHUP)
        orig_int = signal.getsignal(signal.SIGINT)
        with tempfile.TemporaryDirectory() as tmp:
            stop = Path(tmp) / "stop"
            with self.assertRaises(InterruptedError):
                with gpu_guard.supervised(cmd, str(stop), "sigterm") as (proc, out):
                    child_pid = int(out.readline().strip())
                    os.kill(os.getpid(), signal.SIGTERM)
            self.assertIsNotNone(proc.poll())
            self.assertFalse(self._is_pid_alive(child_pid))
            self.assertEqual(json.loads(stop.read_text())["trip_reason"], "InterruptedError")
            self.assertEqual(signal.getsignal(signal.SIGTERM), orig_term)
            self.assertEqual(signal.getsignal(signal.SIGHUP), orig_hup)
            self.assertEqual(signal.getsignal(signal.SIGINT), orig_int)

    def test_startup_checks(self):
        ev = gpu_guard.GuardEvaluator()
        self.assertIsNone(ev.check_startup(healthy_row(), 0))
        self.assertEqual(ev.check_startup(healthy_row(pswpin_d=-1), 0), "vmstat_unreadable")
        self.assertEqual(ev.check_startup(healthy_row(), -1), "journalctl_unavailable")
        self.assertEqual(ev.check_startup(healthy_row(pkg_c=-1), 0), "pkg_temp_unreadable")
        self.assertEqual(ev.check_startup(healthy_row(gt_act=-1), 0), "drm_freq_unreadable")
        self.assertEqual(ev.check_startup(healthy_row(th_therm=-1), 0), "drm_throttle_unreadable")
        self.assertEqual(ev.check_startup(healthy_row(mem_avail_mb=0), 0), "meminfo_unreadable")
        self.assertEqual(ev.check_startup(healthy_row(th_prochot=1), 0), "prochot_before_start")
        self.assertIn("too_warm", ev.check_startup(healthy_row(pkg_c=81), 0))
        self.assertIn("low_mem", ev.check_startup(healthy_row(mem_avail_mb=1200), 0))

    def test_runtime_missing_readings_fail_closed(self):
        for field, val, expected in [
            ("pkg_c", -1, "missing_pkg_temp"),
            ("gt_act", -1, "missing_drm_freq"),
            ("gt_cur", -1, "missing_drm_freq"),
            ("th_therm", -1, "missing_drm_throttle"),
            ("th_prochot", -1, "missing_drm_throttle"),
            ("mem_avail_mb", 0, "missing_meminfo"),
            ("pswpin_d", -1, "missing_vmstat_swap"),
            ("pswpout_d", -1, "missing_vmstat_swap"),
        ]:
            ev = gpu_guard.GuardEvaluator()
            self.assertIsNone(ev.step(healthy_row(), 0.0))
            reason = ev.step(healthy_row(**{field: val}), 0.5)
            self.assertIsNotNone(reason, f"expected trip for {field}={val}")
            self.assertIn(expected, reason)

    def test_prochot_and_pkg_temp(self):
        ev = gpu_guard.GuardEvaluator()
        self.assertIn("prochot", ev.step(healthy_row(th_prochot=1), 0.0))
        ev2 = gpu_guard.GuardEvaluator()
        self.assertIn("pkg_temp_95C>=95C", ev2.step(healthy_row(pkg_c=95), 0.0))

    def test_thermal_streak_6_consecutive(self):
        ev = gpu_guard.GuardEvaluator(therm_streak_limit=6)
        for i in range(5):
            self.assertIsNone(ev.step(healthy_row(th_therm=1), i * 0.5))
        # Reset on a clean sample
        self.assertIsNone(ev.step(healthy_row(th_therm=0), 2.5))
        for i in range(5):
            self.assertIsNone(ev.step(healthy_row(th_therm=1), 3.0 + i * 0.5))
        reason = ev.step(healthy_row(th_therm=1), 5.5)
        self.assertIn("sustained_thermal_throttle_6x", reason)

    def test_sustained_swap_3_intervals(self):
        # 4096-byte pages -> 16 MiB = 4096 pages
        ev = gpu_guard.GuardEvaluator(page_size=4096, swap_mibs_limit=16.0, swap_streak_limit=3)
        self.assertIsNone(ev.step(healthy_row(), 0.0))
        # Interval 1 (0.0 -> 1.0s): 2500 + 2000 = 4500 pages = 17.58 MiB/s
        self.assertIsNone(ev.step(healthy_row(pswpin_d=2500), 0.5))
        self.assertIsNone(ev.step(healthy_row(pswpin_d=2000), 1.0))
        # Interval 2 (1.0 -> 2.0s): swap out spike
        self.assertIsNone(ev.step(healthy_row(pswpout_d=4500), 2.0))
        # Interval 3 (2.0 -> 3.0s): trips
        reason = ev.step(healthy_row(pswpin_d=4200), 3.0)
        self.assertIsNotNone(reason)
        self.assertIn("sustained_swap_3x", reason)

    def test_transient_swap_spike_does_not_trip(self):
        ev = gpu_guard.GuardEvaluator(page_size=4096, swap_mibs_limit=16.0, swap_streak_limit=3)
        self.assertIsNone(ev.step(healthy_row(), 0.0))
        self.assertIsNone(ev.step(healthy_row(pswpin_d=8000), 1.0))
        self.assertIsNone(ev.step(healthy_row(pswpin_d=8000), 2.0))
        self.assertIsNone(ev.step(healthy_row(pswpin_d=0), 3.0))
        self.assertIsNone(ev.step(healthy_row(pswpin_d=8000), 4.0))

    def test_cgroup_memory_event_delta_trips(self):
        ev = gpu_guard.GuardEvaluator(base_cg_events={"high": 0, "max": 0, "oom": 0, "oom_kill": 0})
        self.assertIsNone(ev.step(healthy_row(cg_events={"high": 0, "max": 0, "oom": 0, "oom_kill": 0}), 0.0))
        reason = ev.step(healthy_row(cg_events={"high": 1, "max": 0, "oom": 0, "oom_kill": 0}), 0.5)
        self.assertIn("cgroup_memory_event_high_delta=1", reason)

    def test_suite_abort_sentinel_blocks_next_run(self):
        with tempfile.TemporaryDirectory() as td:
            sentinel = Path(td) / "suite.abort"
            gpu_guard.write_suite_abort(str(sentinel), {"trip_reason": "test"})
            rc = gpu_guard.main(["--suite-abort-file", str(sentinel), "--", "true"])
            self.assertEqual(rc, 99)

    def test_cgroup_memory_detail_and_mem_free(self):
        for field in (
            "mem_free_mb", "cg_mem_current", "cg_mem_anon",
            "cg_mem_file", "cg_mem_shmem", "cg_mem_swap_current",
        ):
            self.assertIn(field, gpu_guard.TELEMETRY_FIELDS)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "memory.events").write_text("high 0\nmax 0\noom 0\noom_kill 0\n")
            (d / "memory.current").write_text("123456\n")
            (d / "memory.swap.current").write_text("4096\n")
            (d / "memory.stat").write_text("anon 1000\nfile 2000\nshmem 300\nother 9\n")
            self.assertEqual(
                gpu_guard.rd_cgroup_memory_detail(d / "memory.events"),
                {
                    "cg_mem_current": 123456,
                    "cg_mem_anon": 1000,
                    "cg_mem_file": 2000,
                    "cg_mem_shmem": 300,
                    "cg_mem_swap_current": 4096,
                },
            )
            mi = d / "meminfo"
            mi.write_text("MemTotal:       16384000 kB\nMemFree:         2048000 kB\n")
            self.assertEqual(gpu_guard.rd_mem_free_mb(str(mi)), 2000)
        self.assertEqual(
            gpu_guard.rd_cgroup_memory_detail(None),
            {
                "cg_mem_current": -1,
                "cg_mem_anon": -1,
                "cg_mem_file": -1,
                "cg_mem_shmem": -1,
                "cg_mem_swap_current": -1,
            },
        )
        self.assertEqual(gpu_guard.rd_mem_free_mb("/nonexistent/meminfo"), -1)

    def test_pressure_trip_psi_reason(self):
        for val in (0.0, 0.99, 1.31, 100.0):
            with self.subTest(accepted_psi=val):
                self.assertIsNone(gpu_guard.pressure_trip(healthy_row(psi_mem_some_avg10=val)))
        for val in (None, -1.0, 100.01, float("nan"), float("inf"), float("-inf"), True):
            with self.subTest(rejected_psi=val):
                self.assertEqual(
                    gpu_guard.pressure_trip(healthy_row(psi_mem_some_avg10=val)),
                    "memory_psi_unreadable",
                )


class TestRecordedTraceReplay(unittest.TestCase):
    def test_replay_rec_code_b4_trips(self):
        p = Path("/home/mdhaarith/.cache/q4xe/p1/guard_s24_record/rec_code_b4.telemetry.csv")
        if not p.exists():
            self.skipTest("rec_code_b4 telemetry missing")
        res = gpu_guard.replay_csv(str(p))
        self.assertTrue(res["tripped"])
        self.assertIn("sustained_swap", res["trip_reason"])

    def test_replay_rec_ord1_b4_trips(self):
        p = Path("/home/mdhaarith/.cache/q4xe/p1/guard_s24_record/rec_ord1_b4.telemetry.csv")
        if not p.exists():
            self.skipTest("rec_ord1_b4 telemetry missing")
        res = gpu_guard.replay_csv(str(p))
        self.assertTrue(res["tripped"])

    def test_replay_ord1_serial_100_trips_thermal_not_swap(self):
        p = Path("/home/mdhaarith/.cache/q4xe/p1/guard_s7/ord1_serial_100.telemetry.csv")
        if not p.exists():
            self.skipTest("ord1_serial_100 telemetry missing")
        res = gpu_guard.replay_csv(str(p))
        self.assertTrue(res["tripped"])
        self.assertIn("sustained_thermal_throttle_6x", res["trip_reason"])

    def test_replay_quiet_synthetic_csv_passes(self):
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as tf:
            tf.write(
                "elapsed_s,pkg_c,fan_rpm,gt_act,gt_cur,th_pl1,th_pl2,th_pl4,th_therm,th_prochot,th_status,"
                "mem_avail_mb,swap_used_mb,pswpin_d,pswpout_d,pl1_uw,pl2_uw\n"
            )
            for i in range(10):
                tf.write(f"{i * 0.5:.2f},62,3200,800,800,0,0,0,0,0,0,12000,100,0,0,19000000,40000000\n")
            path = tf.name
        try:
            res = gpu_guard.replay_csv(path)
            self.assertFalse(res["tripped"], f"unexpected trip: {res}")
            self.assertEqual(res["samples_checked"], 10)
        finally:
            Path(path).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
