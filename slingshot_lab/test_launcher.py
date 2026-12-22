"""Unit tests for slingshot_lab/run.py launcher."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run  # noqa: E402


class LauncherTests(unittest.TestCase):
    def _run_main(self, argv, env=None, readiness_reason=None, o_direct_reason=None,
                  missing_paths=()):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lab = root / "lab"
            lab.mkdir()
            calls = []
            missing = {Path(p) for p in missing_paths}

            def fake_exists(path_obj):
                if path_obj in missing:
                    return False
                if any(path_obj == lab / rel for rel in missing):
                    return False
                return True

            def fake_run(cmd, env=None, check=False):
                calls.append((cmd, env))
                return mock.Mock(returncode=0)

            base_env = {"PATH": "/usr/bin"}
            if env:
                base_env.update(env)

            with (
                mock.patch.object(run, "ROOT", root),
                mock.patch.object(run, "LAB", lab),
                mock.patch.object(run, "MODEL", root / "model"),
                mock.patch.object(run, "STOP", lab / "suite.abort"),
                mock.patch.object(Path, "exists", autospec=True, side_effect=fake_exists),
                mock.patch.object(run, "readiness", return_value=readiness_reason),
                mock.patch.object(run, "check_o_direct", return_value=o_direct_reason),
                mock.patch.object(run.subprocess, "run", side_effect=fake_run),
                mock.patch.dict(os.environ, base_env, clear=True),
                mock.patch.object(sys, "argv", ["run.py", *argv]),
            ):
                rc = run.main()
            return rc, calls, root, lab

    def test_dry_run_skips_subprocess(self):
        rc, calls, _, _ = self._run_main([])
        self.assertEqual(rc, 0)
        self.assertEqual(calls, [])

    def test_serial_settings(self):
        rc, calls, _, _ = self._run_main(["--run"])
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 1)
        cmd, env = calls[0]
        self.assertNotIn("DEEP_SERIAL_DIAG", env)
        self.assertNotIn("DEEP_TAP_MODE", env)
        self.assertEqual(env["DEEP_RS_SEQ"], "0")
        self.assertNotIn("SLINGSHOT_ADAPTIVE", env)
        self.assertNotIn("SLINGSHOT_STREAM_ENABLE", env)
        self.assertNotIn("SLINGSHOT_STREAM_PATHS", env)
        self.assertNotIn("SLINGSHOT_STREAM_MIN_FREE_MIB", env)
        self.assertNotIn("SLINGSHOT_STREAM_CHUNK_BYTES", env)
        self.assertTrue(env["DEEP_Q4V"].endswith("q4_ver_v4.spv"))
        self.assertTrue(env["DEEP_Q2V"].endswith("q2_ver_shx2_r8.spv"))
        self.assertEqual(env["DEEP_Q2V_ROWS"], "8")
        self.assertTrue(env["DEEP_Q2V_K256"].endswith("q2_ver_k256_r32.spv"))
        self.assertEqual(env["DEEP_Q2V_K256_ROWS"], "32")
        self.assertEqual(env["DEEP_Q2V_K256_SG"], "8")
        self.assertTrue(env["DEEP_Q2V_SM"].endswith("q2_vsm_v4_r8s4.spv"))
        self.assertEqual(env["DEEP_Q2V_SM_ROWS"], "8")
        self.assertEqual(env["DEEP_Q2V_SM_SG"], "8")
        self.assertTrue(env["DEEP_Q2GRP"].endswith("q2_slm_r16_m2_fm0.spv"))
        self.assertEqual(env["DEEP_Q2GRP_SG"], "8")
        self.assertTrue(env["DEEP_Q3GRP"].endswith("q3_slm_r16_m2.spv"))
        self.assertEqual(env["DEEP_Q3_ROWS"], "32")
        self.assertEqual(env["DEEP_Q3GRP_SG"], "8")
        self.assertEqual(env["DEEP_Q4V_WIDE_K"], "1")
        self.assertTrue(env["DEEP_Q3V_SM"].endswith("q3_vsm_v4_r4s4.spv"))
        self.assertEqual(env["DEEP_Q3V_SM_ROWS"], "4")
        self.assertEqual(env["DEEP_Q3V_SM_SG"], "8")
        self.assertNotIn("DEEP_Q2V_8K", env)
        self.assertNotIn("DEEP_Q2V_512", env)
        self.assertNotIn("DEEP_Q2V_SM_MAXM", env)
        self.assertTrue(env["DEEP_TOPK_MOE"].endswith("topk_moe_1r16.spv"))
        self.assertEqual(cmd[-2:], ["24", "0"])

    def test_serial_diag_settings(self):
        rc, calls, _, _ = self._run_main(["--run", "--width", "1", "--serial-diag"])
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 1)
        cmd, env = calls[0]
        self.assertEqual(env["DEEP_SERIAL_DIAG"], "1")
        self.assertEqual(env["DEEP_TAP_MODE"], "attn_input")
        self.assertEqual(env["DEEP_RS_SEQ"], "7")
        self.assertEqual(cmd[-2:], ["24", "0"])

    def test_adaptive_width_4(self):
        rc, calls, _, _ = self._run_main(["--run", "--width", "4", "--adaptive"])
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 1)
        cmd, env = calls[0]
        self.assertEqual(env["SLINGSHOT_ADAPTIVE"], "1")
        self.assertNotIn("DEEP_SERIAL_DIAG", env)
        self.assertNotIn("DEEP_TAP_MODE", env)
        self.assertEqual(cmd[-2:], ["24", "3"])

    def test_opt_in_w6(self):
        for width in ("5", "6"):
            rc, calls, _, _ = self._run_main(["--run", "--width", width, "--w6"])
            self.assertEqual(rc, 0)
            self.assertEqual(len(calls), 1)
            _, env = calls[0]
            self.assertEqual(env["DEEP_Q4V"], str(run.HERE / "projection/q4_ver_v3_w6.spv"))

    def test_invalid_combos(self):
        for argv in (
            ["--adaptive"],
            ["--adaptive", "--width", "1"],
            ["--w6", "--width", "4"],
            ["--w6", "--width", "7"],
            ["--serial-diag", "--width", "2"],
            ["--serial-diag", "--width", "4"],
        ):
            with self.assertRaises(SystemExit) as ctx:
                self._run_main(argv)
            self.assertNotEqual(ctx.exception.code, 0)

    def test_no_inherited_deep_overrides(self):
        rc, calls, _, _ = self._run_main(
            ["--run", "--width", "2"],
            env={
                "DEEP_BOGUS": "1",
                "DEEP_CTX": "999",
                "GGML_TEST": "1",
                "LLAMA_TEST": "1",
                "SLINGSHOT_ADAPTIVE": "1",
                "SLINGSHOT_STREAM_ENABLE": "1",
                "SLINGSHOT_STREAM_PATHS": "/bogus/shard.gguf",
                "SLINGSHOT_STREAM_MIN_FREE_MIB": "1",
                "SLINGSHOT_STREAM_CHUNK_BYTES": "1",
                "LD_LIBRARY_PATH": "/bogus/lib",
                "LD_PRELOAD": "/bogus/preload.so",
            },
        )
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 1)
        _, env = calls[0]
        self.assertNotIn("DEEP_BOGUS", env)
        self.assertEqual(env["DEEP_CTX"], "4096")
        self.assertNotIn("GGML_TEST", env)
        self.assertNotIn("LLAMA_TEST", env)
        self.assertNotIn("SLINGSHOT_ADAPTIVE", env)
        self.assertNotIn("SLINGSHOT_STREAM_ENABLE", env)
        self.assertNotIn("SLINGSHOT_STREAM_PATHS", env)
        self.assertNotIn("SLINGSHOT_STREAM_MIN_FREE_MIB", env)
        self.assertNotIn("SLINGSHOT_STREAM_CHUNK_BYTES", env)
        self.assertNotIn("LD_PRELOAD", env)
        ld_parts = env["LD_LIBRARY_PATH"].split(":")
        self.assertEqual(len(ld_parts), 2)
        self.assertTrue(ld_parts[0].endswith("slingshot_llama/build/bin"))
        self.assertTrue(ld_parts[1].endswith("deepbuild/xe"))

    def test_bounded_load_enabled(self):
        rc, calls, root, lab = self._run_main(
            ["--run", "--bounded-load"],
            env={
                "SLINGSHOT_STREAM_ENABLE": "0",
                "SLINGSHOT_STREAM_PATHS": "/bogus/ple.gguf",
                "SLINGSHOT_STREAM_MIN_FREE_MIB": "64",
                "SLINGSHOT_STREAM_CHUNK_BYTES": "512",
                "LD_LIBRARY_PATH": "/bogus/lib",
            },
        )
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 1)
        _, env = calls[0]
        ld_parts = env["LD_LIBRARY_PATH"].split(":")
        self.assertEqual(len(ld_parts), 3)
        self.assertEqual(ld_parts[0], str(lab / "stream"))
        self.assertEqual(ld_parts[1], str(root / "slingshot_llama/build/bin"))
        self.assertEqual(ld_parts[2], str(root / "deepbuild/xe"))
        self.assertEqual(env["SLINGSHOT_STREAM_ENABLE"], "1")
        self.assertEqual(env["SLINGSHOT_STREAM_MIN_FREE_MIB"], "3072")
        self.assertEqual(env["SLINGSHOT_STREAM_CHUNK_BYTES"], "4194304")
        expected_shards = [
            str((root / "model" / f"Qwen4-35B-A3B-Q2_K-0000{i}-of-00003.gguf").resolve())
            for i in (1, 2, 3)
        ]
        stream_paths = env["SLINGSHOT_STREAM_PATHS"].split(":")
        self.assertEqual(stream_paths, expected_shards)
        for path in stream_paths:
            self.assertTrue(Path(path).is_absolute())
            self.assertNotIn("ple", path)
            self.assertNotIn("dflash2", path)

    def test_bounded_load_missing_lib_fails(self):
        with self.assertRaises(SystemExit) as ctx:
            self._run_main(["--bounded-load"], missing_paths=("stream/libllama.so.1",))
        self.assertNotEqual(ctx.exception.code, 0)

    def test_bounded_load_default_disabled_ignores_missing_lib(self):
        rc, calls, _, _ = self._run_main(
            ["--run"],
            missing_paths=("stream/libllama.so.1",),
        )
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 1)
        _, env = calls[0]
        self.assertNotIn("SLINGSHOT_STREAM_ENABLE", env)
        self.assertNotIn("SLINGSHOT_STREAM_PATHS", env)
        self.assertNotIn("SLINGSHOT_STREAM_MIN_FREE_MIB", env)
        self.assertNotIn("SLINGSHOT_STREAM_CHUNK_BYTES", env)
        ld_parts = env["LD_LIBRARY_PATH"].split(":")
        self.assertEqual(len(ld_parts), 2)
        self.assertTrue(ld_parts[0].endswith("slingshot_llama/build/bin"))
        self.assertTrue(ld_parts[1].endswith("deepbuild/xe"))

    def test_qsa_rows_default_off_and_enabled(self):
        rc, calls, _, _ = self._run_main(["--run"], env={"DEEP_QSA_ROWS": "1", "DEEP_QSA_MASK_OPT": "1"})
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 1)
        _, env = calls[0]
        self.assertNotIn("DEEP_QSA_ROWS", env)
        self.assertNotIn("DEEP_QSA_MASK_OPT", env)

        rc, calls, _, _ = self._run_main(["--run", "--qsa-rows"], env={"DEEP_QSA_MASK_OPT": "1"})
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 1)
        _, env = calls[0]
        self.assertEqual(env["DEEP_QSA_ROWS"], "1")
        self.assertNotIn("DEEP_QSA_MASK_OPT", env)

    def test_qsa_rows_missing_spv_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lab = root / "lab"
            lab.mkdir()
            calls = []
            missing_name = "top_k_rows_f16.spv"

            def fake_exists(path_obj):
                return path_obj.name != missing_name

            with (
                mock.patch.object(run, "ROOT", root),
                mock.patch.object(run, "LAB", lab),
                mock.patch.object(run, "MODEL", root / "model"),
                mock.patch.object(run, "STOP", lab / "suite.abort"),
                mock.patch.object(Path, "exists", autospec=True, side_effect=fake_exists),
                mock.patch.object(run, "readiness", return_value=None),
                mock.patch.object(run, "check_o_direct", return_value=None),
                mock.patch.object(run.subprocess, "run", side_effect=lambda *a, **k: calls.append(a)),
                mock.patch.object(sys, "argv", ["run.py", "--qsa-rows"]),
            ):
                with self.assertRaises(SystemExit) as ctx:
                    run.main()
            self.assertNotEqual(ctx.exception.code, 0)
            self.assertEqual(calls, [])

    def test_o_direct_failure_blocks_run(self):
        rc, calls, _, _ = self._run_main(["--run"], o_direct_reason="O_DIRECT unsupported")
        self.assertEqual(rc, 99)
        self.assertEqual(calls, [])

    def test_tiny_draft_default_min_prob_and_no_dflash_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lab = root / "lab"
            lab.mkdir()
            tiny_path = root / "tiny.bin"
            tiny_path.write_bytes(b"tiny")
            calls = []
            o_direct_checked = []
            existence_checked = []

            def fake_exists(path_obj):
                existence_checked.append(str(path_obj))
                return "dflash2" not in str(path_obj)

            def fake_o_direct(paths):
                o_direct_checked.extend(str(p) for p in paths)
                return None

            def fake_run(cmd, env=None, check=False):
                calls.append((cmd, env))
                return mock.Mock(returncode=0)

            with (
                mock.patch.object(run, "ROOT", root),
                mock.patch.object(run, "LAB", lab),
                mock.patch.object(run, "MODEL", root / "model"),
                mock.patch.object(run, "STOP", lab / "suite.abort"),
                mock.patch.object(Path, "exists", autospec=True, side_effect=fake_exists),
                mock.patch.object(run, "readiness", return_value=None),
                mock.patch.object(run, "check_o_direct", side_effect=fake_o_direct),
                mock.patch.object(run.subprocess, "run", side_effect=fake_run),
                mock.patch.dict(os.environ, {
                    "PATH": "/usr/bin",
                    "SLINGSHOT_TINY_DRAFT": "/bogus/inherited",
                    "SLINGSHOT_MIN_PROB": "0.99",
                    "LLAMA_DFLASH2_SKIP_ANCHOR": "1",
                }, clear=True),
                mock.patch.object(sys, "argv", ["run.py", "--run", "--width", "4", "--tiny-draft", str(tiny_path)]),
            ):
                rc = run.main()
            self.assertEqual(rc, 0)
            self.assertEqual(len(calls), 1)
            cmd, env = calls[0]
            self.assertEqual(env["SLINGSHOT_TINY_DRAFT"], str(tiny_path.resolve()))
            self.assertEqual(env["SLINGSHOT_MIN_PROB"], "0.65")
            self.assertNotIn("LLAMA_DFLASH2_SKIP_ANCHOR", env)
            self.assertNotIn("SLINGSHOT_ADAPTIVE", env)
            self.assertEqual(cmd[-2:], ["24", "3"])
            self.assertFalse(any("dflash2" in p for p in existence_checked))
            self.assertFalse(any("dflash2" in p for p in o_direct_checked))
            self.assertNotIn(str(tiny_path.resolve()), o_direct_checked)

    def test_tiny_draft_custom_min_prob_and_env_sanitized(self):
        for prob_arg in ("0", "0.5", "0.75", "1"):
            rc, calls, root, _ = self._run_main(
                ["--run", "--width", "2", "--tiny-draft", "my_tiny.bin", "--min-prob", prob_arg],
                env={
                    "SLINGSHOT_TINY_DRAFT": "/bogus/tiny",
                    "SLINGSHOT_MIN_PROB": "0.123",
                },
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(calls), 1)
            cmd, env = calls[0]
            self.assertEqual(env["SLINGSHOT_TINY_DRAFT"], str(Path("my_tiny.bin").resolve()))
            self.assertEqual(env["SLINGSHOT_MIN_PROB"], str(float(prob_arg)))
            self.assertEqual(cmd[-2:], ["24", "1"])

    def test_tiny_draft_missing_file_fails(self):
        with self.assertRaises(SystemExit) as ctx:
            self._run_main(
                ["--width", "4", "--tiny-draft", "/nonexistent/tiny.bin"],
                missing_paths=("/nonexistent/tiny.bin",),
            )
        self.assertNotEqual(ctx.exception.code, 0)

    def test_tiny_draft_invalid_combos_and_min_prob(self):
        for argv in (
            ["--min-prob", "0.5"],
            ["--min-prob", "0.65", "--width", "4"],
            ["--tiny-draft", "tiny.bin"],
            ["--tiny-draft", "tiny.bin", "--width", "1"],
            ["--tiny-draft", "tiny.bin", "--width", "9"],
            ["--tiny-draft", "tiny.bin", "--width", "4", "--adaptive"],
            ["--tiny-draft", "tiny.bin", "--width", "4", "--serial-diag"],
            ["--tiny-draft", "tiny.bin", "--width", "4", "--min-prob", "-0.01"],
            ["--tiny-draft", "tiny.bin", "--width", "4", "--min-prob", "1.01"],
            ["--tiny-draft", "tiny.bin", "--width", "4", "--min-prob", "nan"],
            ["--tiny-draft", "tiny.bin", "--width", "4", "--min-prob", "inf"],
            ["--tiny-draft", "tiny.bin", "--width", "4", "--min-prob", "-inf"],
        ):
            with self.assertRaises(SystemExit) as ctx:
                self._run_main(argv)
            self.assertNotEqual(ctx.exception.code, 0)

    def test_q3_short_default_off(self):
        rc, calls, root, _ = self._run_main(
            ["--run"],
            env={"DEEP_Q3GRP_V": "/bogus/v.spv", "DEEP_Q3_ROWS_V": "99"},
            missing_paths=(run.HERE / "projection/q3_short.spv",),
        )
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 1)
        _, env = calls[0]
        self.assertEqual(env["DEEP_Q3GRP"], str(root / "deep/q3_slm_r16_m2.spv"))
        self.assertEqual(env["DEEP_Q3_ROWS"], "32")
        self.assertEqual(env["DEEP_Q3GRP_SG"], "8")
        self.assertNotIn("DEEP_Q3GRP_V", env)
        self.assertNotIn("DEEP_Q3_ROWS_V", env)

    def test_q3_short_enabled(self):
        rc, calls, root, _ = self._run_main(["--run", "--q3-short"])
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 1)
        _, env = calls[0]
        self.assertEqual(env["DEEP_Q3GRP"], str(run.HERE / "projection/q3_short.spv"))
        self.assertEqual(env["DEEP_Q3GRP_V"], str(root / "deep/q3_slm_r16_m2.spv"))
        self.assertEqual(env["DEEP_Q3_ROWS"], "16")
        self.assertEqual(env["DEEP_Q3_ROWS_V"], "32")
        self.assertEqual(env["DEEP_Q3GRP_V_SG"], "8")
        self.assertEqual(env["DEEP_Q3GRP_SG"], "0")

    def test_q3_short_missing_files_fail(self):
        for missing_rel in (
            run.HERE / "projection/q3_short.spv",
            "deep/q3_slm_r16_m2.spv",
        ):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                lab = root / "lab"
                lab.mkdir()
                missing_path = missing_rel if isinstance(missing_rel, Path) else root / missing_rel
                calls = []
                with (
                    mock.patch.object(run, "ROOT", root),
                    mock.patch.object(run, "LAB", lab),
                    mock.patch.object(run, "MODEL", root / "model"),
                    mock.patch.object(run, "STOP", lab / "suite.abort"),
                    mock.patch.object(Path, "exists", autospec=True, side_effect=lambda p: p != missing_path),
                    mock.patch.object(run, "readiness", return_value=None),
                    mock.patch.object(run, "check_o_direct", return_value=None),
                    mock.patch.object(run.subprocess, "run", side_effect=lambda *a, **k: calls.append(a)),
                    mock.patch.object(sys, "argv", ["run.py", "--q3-short"]),
                ):
                    with self.assertRaises(SystemExit) as ctx:
                        run.main()
                self.assertNotEqual(ctx.exception.code, 0)
                self.assertEqual(calls, [])

    def test_tiny_draft_env_stripped_when_unused(self):
        rc, calls, _, _ = self._run_main(
            ["--run", "--width", "2"],
            env={
                "SLINGSHOT_TINY_DRAFT": "/bogus/tiny",
                "SLINGSHOT_MIN_PROB": "0.5",
            },
        )
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 1)
        _, env = calls[0]
        self.assertNotIn("SLINGSHOT_TINY_DRAFT", env)
        self.assertNotIn("SLINGSHOT_MIN_PROB", env)
        self.assertEqual(env["LLAMA_DFLASH2_SKIP_ANCHOR"], "1")


if __name__ == "__main__":
    unittest.main()
