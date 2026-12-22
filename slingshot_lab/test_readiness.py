"""Unit tests for run.readiness() using stdlib unittest and mocks."""
from pathlib import Path
import sys
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run


class ReadinessTests(unittest.TestCase):
    def test_abort_sentinel(self):
        with mock.patch.object(Path, "exists", return_value=True):
            res = run.readiness()
        self.assertIn("previous failure requires review", res)

    def test_active_service(self):
        with (
            mock.patch.object(Path, "exists", return_value=False),
            mock.patch.object(run.subprocess, "check_output", return_value="active\n"),
        ):
            res = run.readiness()
        self.assertEqual(res, "production service state: active")

    def test_lab_worker_present(self):
        fake_comm = Path("/proc/12345/comm")
        with (
            mock.patch.object(Path, "exists", return_value=False),
            mock.patch.object(run.subprocess, "check_output", return_value="inactive\n"),
            mock.patch.object(Path, "glob", return_value=[fake_comm]),
            mock.patch.object(run.guard, "rd_str", return_value="xe_chat"),
        ):
            res = run.readiness()
        self.assertEqual(res, "another lab worker: xe_chat")

    def test_low_memory(self):
        with (
            mock.patch.object(Path, "exists", return_value=False),
            mock.patch.object(run.subprocess, "check_output", return_value="inactive\n"),
            mock.patch.object(Path, "glob", return_value=[]),
            mock.patch.object(run.guard, "rd_meminfo", return_value=(16383, 0)),
        ):
            res = run.readiness()
        self.assertIn("below 16384 MiB", res)

    def test_low_mem_free(self):
        with (
            mock.patch.object(Path, "exists", return_value=False),
            mock.patch.object(run.subprocess, "check_output", return_value="inactive\n"),
            mock.patch.object(Path, "glob", return_value=[]),
            mock.patch.object(run.guard, "rd_meminfo", return_value=(20000, 0)),
            mock.patch.object(run.guard, "rd_mem_free_mb", return_value=12287),
        ):
            res = run.readiness()
        self.assertIn("below 12288 MiB", res)

    def test_missing_mem_free(self):
        with (
            mock.patch.object(Path, "exists", return_value=False),
            mock.patch.object(run.subprocess, "check_output", return_value="inactive\n"),
            mock.patch.object(Path, "glob", return_value=[]),
            mock.patch.object(run.guard, "rd_meminfo", return_value=(20000, 0)),
            mock.patch.object(run.guard, "rd_mem_free_mb", return_value=-1),
        ):
            res = run.readiness()
        self.assertEqual(res, "free memory missing or unreadable")

    def test_psi_pressure(self):
        for val in (0.0, 1.31, 100.0):
            with self.subTest(accepted_psi=val):
                with (
                    mock.patch.object(Path, "exists", return_value=False),
                    mock.patch.object(run.subprocess, "check_output", return_value="inactive\n"),
                    mock.patch.object(Path, "glob", return_value=[]),
                    mock.patch.object(run.guard, "rd_meminfo", return_value=(20000, 0)),
                    mock.patch.object(run.guard, "rd_mem_free_mb", return_value=12288),
                    mock.patch.object(run.guard, "rd_psi_mem_some_avg10", return_value=val),
                    mock.patch.object(run.guard, "discover_sensors", return_value=(None, None, None)),
                    mock.patch.object(run.guard, "discover_cgroup_memory_events", return_value=None),
                    mock.patch.object(run.guard, "rd_vmstat_swap", return_value=(0, 0)),
                    mock.patch.object(run.guard, "sample_system", return_value=({}, 0, 0)),
                    mock.patch.object(run.guard, "count_kernel_hangs", return_value=(0, [])),
                    mock.patch.object(run.guard.GuardEvaluator, "check_startup", return_value=None),
                ):
                    res = run.readiness()
                self.assertIsNone(res)
        for val in (None, -1.0, 100.01, float("nan"), float("inf"), float("-inf"), True):
            with self.subTest(rejected_psi=val):
                with (
                    mock.patch.object(Path, "exists", return_value=False),
                    mock.patch.object(run.subprocess, "check_output", return_value="inactive\n"),
                    mock.patch.object(Path, "glob", return_value=[]),
                    mock.patch.object(run.guard, "rd_meminfo", return_value=(20000, 0)),
                    mock.patch.object(run.guard, "rd_mem_free_mb", return_value=12288),
                    mock.patch.object(run.guard, "rd_psi_mem_some_avg10", return_value=val),
                ):
                    res = run.readiness()
                self.assertEqual(res, "missing or invalid PSI")


    def test_o_direct_supported(self):
        paths = [Path("/tmp/a.gguf"), Path("/tmp/b.gguf")]
        with (
            mock.patch.object(run.os, "O_DIRECT", 0o40000, create=True),
            mock.patch.object(run.os, "open", side_effect=[10, 11]) as m_open,
            mock.patch.object(run.os, "close") as m_close,
            mock.patch.object(run.os, "read") as m_read,
        ):
            res = run.check_o_direct(paths)
        self.assertIsNone(res)
        self.assertEqual(
            m_open.call_args_list,
            [mock.call(p, run.os.O_RDONLY | 0o40000) for p in paths],
        )
        self.assertEqual(m_close.call_args_list, [mock.call(10), mock.call(11)])
        m_read.assert_not_called()

    def test_o_direct_unsupported(self):
        paths = [Path("/tmp/a.gguf")]
        err = OSError(22, "Invalid argument")
        with (
            mock.patch.object(run.os, "O_DIRECT", 0o40000, create=True),
            mock.patch.object(run.os, "open", side_effect=err),
            mock.patch.object(run.os, "close") as m_close,
        ):
            res = run.check_o_direct(paths)
        self.assertIn("O_DIRECT unsupported", res)
        self.assertIn("Invalid argument", res)
        m_close.assert_not_called()

    def test_o_direct_missing_flag(self):
        with mock.patch.object(run.os, "O_DIRECT", create=True):
            delattr(run.os, "O_DIRECT")
            res = run.check_o_direct([Path("/tmp/a.gguf")])
        self.assertIn("O_DIRECT is not supported", res)


if __name__ == "__main__":
    unittest.main()
