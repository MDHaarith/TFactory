#!/usr/bin/env python3
"""Hardened fail-closed continuous-telemetry GPU supervisor (Slingshot §3).

Changes over /home/mdhaarith/.cache/q4xe/deep/gpu_guard.py (original preserved):
  1. Rejects relaxed or disabled safety limits (including --allow-warm,
     --max-pkg-c > 95, --max-start-c > 80, --therm-streak-limit 0 or > 6,
     --poll-s > 0.5, --min-mem-mb < 1024, --max-sec > 300, relaxed swap limits).
  2. Fails closed on missing/unreadable critical readings both at startup AND
     during the run (package temp, DRM freq/throttle, meminfo, vmstat swap,
     journalctl).
  3. Enforces sustained swap protection per §3: >= 16 MiB/s of swap-ins OR
     swap-outs across 3 consecutive >= 1-second intervals (computed from page
     counter deltas, actual SC_PAGE_SIZE, and elapsed time), including during
     model load.
  4. Monitors cgroup memory.events (high/max/oom/oom_kill deltas) and
     /proc/pressure/memory when present; marks unavailable sensors explicitly.
  5. Supports suite-level abort via --suite-abort-file: refuses to start if a
     prior run tripped, and writes the trip record on any failure.
  6. Supports offline CSV replay via --replay-csv without touching the GPU.
"""
import argparse
from contextlib import contextmanager
import csv
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

DEFAULT_MAX_PKG_C = 95
DEFAULT_MAX_START_C = 80
DEFAULT_MIN_MEM_MB = 1024
DEFAULT_MAX_SEC = 300.0
DEFAULT_POLL_S = 0.5
DEFAULT_THERM_STREAK = 6
DEFAULT_SWAP_MIBS = 16.0
DEFAULT_SWAP_STREAK = 3
DEFAULT_SWAP_WINDOW_S = 1.0

HANG_RE = re.compile(
    r"GPU HANG|preemption time out|context reset|Fence expiration|Out of memory:|i915.*fault",
    re.I,
)
BAD_OUT_RE = re.compile(
    r"ErrorDeviceLost|device lost on Vulkan|GGML_ASSERT|terminate called after throwing",
    re.I,
)
TELEMETRY_FIELDS = [
    "elapsed_s", "pkg_c", "fan_rpm", "gt_act", "gt_cur",
    "th_pl1", "th_pl2", "th_pl4", "th_therm", "th_prochot", "th_status",
    "mem_avail_mb", "mem_free_mb", "swap_used_mb", "pswpin_d", "pswpout_d",
    "swap_in_mibs", "swap_out_mibs", "pl1_uw", "pl2_uw",
    "cg_mem_current", "cg_mem_anon", "cg_mem_file", "cg_mem_shmem", "cg_mem_swap_current",
    "cg_mem_high_d", "cg_mem_max_d", "cg_mem_oom_d", "cg_mem_oom_kill_d",
    "psi_mem_some_avg10",
]


def rd_str(p) -> str:
    try:
        return Path(p).read_text().strip()
    except OSError:
        return ""


def rd_int(p, default: int = -1) -> int:
    s = rd_str(p)
    try:
        return int(s)
    except ValueError:
        return default


def validate_limits(args) -> Optional[str]:
    """Return an error string if any safety limit is relaxed or disabled."""
    if getattr(args, "allow_warm", False):
        return "--allow-warm is rejected (relaxed start temperature limit)"
    if args.max_pkg_c <= 0 or args.max_pkg_c > DEFAULT_MAX_PKG_C:
        return f"--max-pkg-c={args.max_pkg_c} exceeds strict limit {DEFAULT_MAX_PKG_C}"
    if args.max_start_c <= 0 or args.max_start_c > DEFAULT_MAX_START_C:
        return f"--max-start-c={args.max_start_c} exceeds strict limit {DEFAULT_MAX_START_C}"
    if args.max_start_c >= args.max_pkg_c:
        return f"--max-start-c={args.max_start_c} must be < --max-pkg-c={args.max_pkg_c}"
    if args.min_mem_mb < DEFAULT_MIN_MEM_MB:
        return f"--min-mem-mb={args.min_mem_mb} below strict floor {DEFAULT_MIN_MEM_MB}"
    if not 0 < args.max_sec <= DEFAULT_MAX_SEC:
        return f"--max-sec={args.max_sec} outside strict bounds (0, {DEFAULT_MAX_SEC}]"
    if not 0 < args.poll_s <= DEFAULT_POLL_S:
        return f"--poll-s={args.poll_s} outside strict bounds (0, {DEFAULT_POLL_S}]"
    if args.therm_streak_limit <= 0 or args.therm_streak_limit > DEFAULT_THERM_STREAK:
        return f"--therm-streak-limit={args.therm_streak_limit} outside strict bounds [1, {DEFAULT_THERM_STREAK}]"
    if not 0 < args.swap_mibs_limit <= DEFAULT_SWAP_MIBS:
        return f"--swap-mibs-limit={args.swap_mibs_limit} outside strict bounds (0, {DEFAULT_SWAP_MIBS}]"
    if args.swap_streak_limit <= 0 or args.swap_streak_limit > DEFAULT_SWAP_STREAK:
        return f"--swap-streak-limit={args.swap_streak_limit} outside strict bounds [1, {DEFAULT_SWAP_STREAK}]"
    return None


def discover_sensors():
    drm_gt = None
    for d in sorted(Path("/sys/class/drm").glob("card*")):
        if "-" in d.name:
            continue
        if rd_str(d / "device/vendor") == "0x8086" and (d / "gt/gt0/rps_act_freq_mhz").exists():
            drm_gt = d / "gt/gt0"
            break
    pkg_temp = None
    fan_rpm = None
    for h in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        name = rd_str(h / "name")
        if name == "coretemp":
            for i in range(1, 16):
                lbl = rd_str(h / f"temp{i}_label")
                if "Package id 0" in lbl:
                    pkg_temp = h / f"temp{i}_input"
                    break
        elif name == "hp_ec_fan" and (h / "fan1_input").exists():
            fan_rpm = h / "fan1_input"
    return drm_gt, pkg_temp, fan_rpm


def discover_cgroup_memory_events() -> Optional[Path]:
    cg = rd_str("/proc/self/cgroup")
    for line in cg.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[0] == "0":
            rel = parts[2].lstrip("/")
            p = Path("/sys/fs/cgroup") / rel / "memory.events"
            if p.exists():
                return p
    return None


def rd_cgroup_memory_events(path: Optional[Path]) -> Optional[Dict[str, int]]:
    if path is None:
        return None
    txt = rd_str(path)
    if not txt:
        return None
    out: Dict[str, int] = {}
    for line in txt.splitlines():
        parts = line.split()
        if len(parts) == 2:
            try:
                out[parts[0]] = int(parts[1])
            except ValueError:
                continue
    return out if out else None


def rd_cgroup_memory_detail(cg_path: Optional[Path]) -> Dict[str, int]:
    out = {
        "cg_mem_current": -1,
        "cg_mem_anon": -1,
        "cg_mem_file": -1,
        "cg_mem_shmem": -1,
        "cg_mem_swap_current": -1,
    }
    if cg_path is None:
        return out
    cg_dir = cg_path.parent
    out["cg_mem_current"] = rd_int(cg_dir / "memory.current")
    out["cg_mem_swap_current"] = rd_int(cg_dir / "memory.swap.current")
    stat_txt = rd_str(cg_dir / "memory.stat")
    for line in stat_txt.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in ("anon", "file", "shmem"):
            try:
                out[f"cg_mem_{parts[0]}"] = int(parts[1])
            except ValueError:
                continue
    return out


def rd_mem_free_mb(path: str = "/proc/meminfo") -> int:
    try:
        for line in Path(path).read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].rstrip(":") == "MemFree":
                return int(parts[1]) // 1024
    except (OSError, ValueError):
        return -1
    return -1


def valid_psi_avg10(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0.0 <= value <= 100.0
    )


def pressure_trip(row: dict) -> Optional[str]:
    if not {"high", "max", "oom", "oom_kill"} <= (row["cg_events"] or {}).keys():
        return "missing_memory_events"
    psi = row["psi_mem_some_avg10"]
    if not valid_psi_avg10(psi):
        return "memory_psi_unreadable"
    if os.environ.get("SLINGSHOT_ISOLATED"):
        if any(Path("/sys/fs/cgroup").glob("user.slice/user-*.slice/user@*.service/*/qwen4-gpu.service")):
            return "production_service_active"
    return None


def rd_psi_mem_some_avg10() -> float:
    txt = rd_str("/proc/pressure/memory")
    for line in txt.splitlines():
        if line.startswith("some "):
            for tok in line.split()[1:]:
                if tok.startswith("avg10="):
                    try:
                        return float(tok.split("=", 1)[1])
                    except ValueError:
                        return -1.0
    return -1.0


def rd_meminfo() -> Tuple[int, int]:
    vals: Dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                vals[parts[0].rstrip(":")] = int(parts[1])
    except (OSError, ValueError):
        return -1, -1
    if "MemAvailable" not in vals or "SwapTotal" not in vals or "SwapFree" not in vals:
        return -1, -1
    mem_av = vals["MemAvailable"] // 1024
    sw_used = (vals["SwapTotal"] - vals["SwapFree"]) // 1024
    return mem_av, sw_used


def rd_vmstat_swap() -> Tuple[int, int]:
    pin = pout = -1
    try:
        for line in Path("/proc/vmstat").read_text().splitlines():
            if line.startswith("pswpin "):
                pin = int(line.split()[1])
            elif line.startswith("pswpout "):
                pout = int(line.split()[1])
    except (OSError, ValueError):
        return -1, -1
    return pin, pout


def count_kernel_hangs() -> Tuple[int, List[str]]:
    try:
        r = subprocess.run(
            [
                "journalctl", "-k", "-b", "--no-pager", "-g",
                "GPU HANG|preemption time out|context reset|Fence expiration|Out of memory:",
            ],
            capture_output=True, text=True, timeout=5,
        )
        # journalctl returns 1 when no entries match; treat other non-zero as unavailable
        if r.returncode not in (0, 1) or r.stderr.strip():
            return -1, []
        lines = [ln for ln in r.stdout.splitlines() if HANG_RE.search(ln)]
        return len(lines), lines[-5:]
    except Exception:
        return -1, []


def sample_system(drm_gt, pkg_temp, fan_rpm, prev_pin: int, prev_pout: int, cg_path: Optional[Path]):
    pkg_raw = rd_int(pkg_temp) if pkg_temp else -1
    pkg_c = pkg_raw // 1000 if pkg_raw > 1000 else pkg_raw
    fan = rd_int(fan_rpm) if fan_rpm else -1
    gt_act = rd_int(drm_gt / "rps_act_freq_mhz") if drm_gt else -1
    gt_cur = rd_int(drm_gt / "rps_cur_freq_mhz") if drm_gt else -1
    th_pl1 = rd_int(drm_gt / "throttle_reason_pl1") if drm_gt else -1
    th_pl2 = rd_int(drm_gt / "throttle_reason_pl2") if drm_gt else -1
    th_pl4 = rd_int(drm_gt / "throttle_reason_pl4") if drm_gt else -1
    th_therm = rd_int(drm_gt / "throttle_reason_thermal") if drm_gt else -1
    th_prochot = rd_int(drm_gt / "throttle_reason_prochot") if drm_gt else -1
    th_status = rd_int(drm_gt / "throttle_reason_status") if drm_gt else -1
    pl1_uw = rd_int("/sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw")
    pl2_uw = rd_int("/sys/class/powercap/intel-rapl:0/constraint_1_power_limit_uw")
    mem_av, sw_used = rd_meminfo()
    mem_free = rd_mem_free_mb()
    pin, pout = rd_vmstat_swap()
    cg_ev = rd_cgroup_memory_events(cg_path)
    cg_detail = rd_cgroup_memory_detail(cg_path)
    psi_some = rd_psi_mem_some_avg10()
    pin_d = (pin - prev_pin) if (pin >= 0 and prev_pin >= 0) else -1
    pout_d = (pout - prev_pout) if (pout >= 0 and prev_pout >= 0) else -1
    row = {
        "pkg_c": pkg_c, "fan_rpm": fan, "gt_act": gt_act, "gt_cur": gt_cur,
        "th_pl1": th_pl1, "th_pl2": th_pl2, "th_pl4": th_pl4,
        "th_therm": th_therm, "th_prochot": th_prochot, "th_status": th_status,
        "mem_avail_mb": mem_av, "mem_free_mb": mem_free, "swap_used_mb": sw_used,
        "pswpin_d": pin_d, "pswpout_d": pout_d,
        "pl1_uw": pl1_uw, "pl2_uw": pl2_uw,
        "cg_events": cg_ev,
        "psi_mem_some_avg10": psi_some,
        **cg_detail,
    }
    return row, pin, pout


class GuardEvaluator:
    """Stateful evaluator for startup and runtime safety checks (unit-testable)."""

    def __init__(
        self,
        max_pkg_c: int = DEFAULT_MAX_PKG_C,
        max_start_c: int = DEFAULT_MAX_START_C,
        min_mem_mb: int = DEFAULT_MIN_MEM_MB,
        max_sec: float = DEFAULT_MAX_SEC,
        therm_streak_limit: int = DEFAULT_THERM_STREAK,
        swap_mibs_limit: float = DEFAULT_SWAP_MIBS,
        swap_streak_limit: int = DEFAULT_SWAP_STREAK,
        swap_window_s: float = DEFAULT_SWAP_WINDOW_S,
        page_size: Optional[int] = None,
        base_cg_events: Optional[Dict[str, int]] = None,
        require_drm_gt: bool = True,
    ):
        self.max_pkg_c = max_pkg_c
        self.max_start_c = max_start_c
        self.min_mem_mb = min_mem_mb
        self.max_sec = max_sec
        self.therm_streak_limit = therm_streak_limit
        self.swap_mibs_limit = swap_mibs_limit
        self.swap_streak_limit = swap_streak_limit
        self.swap_window_s = swap_window_s
        self.page_size = page_size if page_size is not None else os.sysconf("SC_PAGE_SIZE")
        self.base_cg_events = dict(base_cg_events) if base_cg_events is not None else None
        self.require_drm_gt = require_drm_gt

        self.therm_streak = 0
        self.swap_streak = 0
        self.swap_acc_in = 0
        self.swap_acc_out = 0
        self.swap_acc_dt = 0.0
        self.last_elapsed: Optional[float] = None
        self.last_swap_in_mibs = 0.0
        self.last_swap_out_mibs = 0.0

    def check_startup(self, row: dict, base_hangs: int) -> Optional[str]:
        if base_hangs < 0:
            return "journalctl_unavailable"
        if row.get("pkg_c", -1) < 0:
            return "pkg_temp_unreadable"
        if self.require_drm_gt:
            if row.get("gt_act", -1) < 0 or row.get("gt_cur", -1) < 0:
                return "drm_freq_unreadable"
            if row.get("th_therm", -1) < 0 or row.get("th_prochot", -1) < 0:
                return "drm_throttle_unreadable"
        if row.get("mem_avail_mb", -1) <= 0:
            return "meminfo_unreadable"
        if min(row.get("pswpin_d",-1), row.get("pswpout_d",-1)) < 0:
            return "vmstat_unreadable"
        if row.get("th_prochot") == 1:
            return "prochot_before_start"
        if row["mem_avail_mb"] < self.min_mem_mb + 512:
            return f"low_mem_before_start_avail_mb={row['mem_avail_mb']}"
        if row["pkg_c"] > self.max_start_c:
            return f"too_warm_before_start_pkg_c={row['pkg_c']}_max_start_c={self.max_start_c}"
        return None

    def step(self, row: dict, elapsed_s: float) -> Optional[str]:
        # 1. Fail closed on missing critical telemetry during the run
        if row.get("pkg_c", -1) < 0:
            return f"missing_pkg_temp@{elapsed_s:.2f}s"
        if self.require_drm_gt:
            if row.get("gt_act", -1) < 0 or row.get("gt_cur", -1) < 0:
                return f"missing_drm_freq@{elapsed_s:.2f}s"
            if row.get("th_therm", -1) < 0 or row.get("th_prochot", -1) < 0:
                return f"missing_drm_throttle@{elapsed_s:.2f}s"
        if row.get("mem_avail_mb", -1) <= 0:
            return f"missing_meminfo@{elapsed_s:.2f}s"
        pin_d = row.get("pswpin_d", -1)
        pout_d = row.get("pswpout_d", -1)
        if pin_d < 0 or pout_d < 0:
            return f"missing_vmstat_swap@{elapsed_s:.2f}s"

        # 2. Immediate thermal / PROCHOT / memory / timeout checks
        if row["th_prochot"] == 1:
            return f"prochot_asserted@{elapsed_s:.2f}s"
        if row["pkg_c"] >= self.max_pkg_c:
            return f"pkg_temp_{row['pkg_c']}C>={self.max_pkg_c}C@{elapsed_s:.2f}s"
        if row["mem_avail_mb"] < self.min_mem_mb:
            return f"low_mem_{row['mem_avail_mb']}MB@{elapsed_s:.2f}s"
        if elapsed_s >= self.max_sec:
            return f"wall_timeout_{elapsed_s:.2f}s"

        # 3. Sustained thermal throttling check
        if row["th_therm"] == 1:
            self.therm_streak += 1
            if self.therm_streak >= self.therm_streak_limit:
                return f"sustained_thermal_throttle_{self.therm_streak}x@{elapsed_s:.2f}s"
        else:
            self.therm_streak = 0

        # 4. Sustained swap rate check over >= 1.0s intervals
        if self.last_elapsed is None:
            self.last_elapsed = elapsed_s
            self.last_swap_in_mibs = 0.0
            self.last_swap_out_mibs = 0.0
        else:
            dt = max(0.0, elapsed_s - self.last_elapsed)
            self.last_elapsed = elapsed_s
            self.swap_acc_in += pin_d
            self.swap_acc_out += pout_d
            self.swap_acc_dt += dt
            if self.swap_acc_dt >= self.swap_window_s:
                in_mibs = (self.swap_acc_in * self.page_size) / (1048576.0 * self.swap_acc_dt)
                out_mibs = (self.swap_acc_out * self.page_size) / (1048576.0 * self.swap_acc_dt)
                self.last_swap_in_mibs = in_mibs
                self.last_swap_out_mibs = out_mibs
                if in_mibs >= self.swap_mibs_limit or out_mibs >= self.swap_mibs_limit:
                    self.swap_streak += 1
                    if self.swap_streak >= self.swap_streak_limit:
                        return (
                            f"sustained_swap_{self.swap_streak}x"
                            f"_in={in_mibs:.1f}MiBs_out={out_mibs:.1f}MiBs@{elapsed_s:.2f}s"
                        )
                else:
                    self.swap_streak = 0
                self.swap_acc_in = 0
                self.swap_acc_out = 0
                self.swap_acc_dt = 0.0

        # 5. Cgroup memory.events delta checks
        cg_ev = row.get("cg_events")
        if self.base_cg_events is not None and (not cg_ev or not self.base_cg_events.keys() <= cg_ev.keys()):
            return "missing_cgroup_events"
        if cg_ev is not None and self.base_cg_events is not None:
            for k in ("oom", "oom_kill", "max"):
                d = cg_ev.get(k, 0) - self.base_cg_events.get(k, 0)
                if d > 0:
                    return f"cgroup_memory_event_{k}_delta={d}@{elapsed_s:.2f}s"
            d_high = cg_ev.get("high", 0) - self.base_cg_events.get("high", 0)
            if d_high > 0:
                return f"cgroup_memory_event_high_delta={d_high}@{elapsed_s:.2f}s"

        return None


def replay_csv(csv_path: str, evaluator: Optional[GuardEvaluator] = None) -> dict:
    """Replay a recorded telemetry CSV through GuardEvaluator without GPU load."""
    ev = evaluator if evaluator is not None else GuardEvaluator()
    trip_reason = None
    trip_elapsed = None
    samples = 0
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            el = float(raw["elapsed_s"])
            row = {
                k: int(raw[k]) if raw.get(k, "") not in ("", None) else -1
                for k in (
                    "pkg_c", "fan_rpm", "gt_act", "gt_cur",
                    "th_pl1", "th_pl2", "th_pl4", "th_therm", "th_prochot", "th_status",
                    "mem_avail_mb", "swap_used_mb", "pswpin_d", "pswpout_d", "pl1_uw", "pl2_uw",
                )
            }
            samples += 1
            reason = ev.step(row, el)
            if reason is not None:
                trip_reason = reason
                trip_elapsed = el
                break
    return {
        "csv": csv_path,
        "samples_checked": samples,
        "tripped": trip_reason is not None,
        "trip_reason": trip_reason,
        "trip_elapsed_s": trip_elapsed,
    }


def write_suite_abort(path: Optional[str], payload: dict) -> None:
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(p)


def _pg_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def kill_group(proc) -> None:
    pgid = proc.pid
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        proc.poll()
        return
    except OSError:
        pass
    for _ in range(20):
        proc.poll()
        if not _pg_alive(pgid):
            return
        time.sleep(0.1)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        pass
    for _ in range(20):
        proc.poll()
        if not _pg_alive(pgid):
            return
        time.sleep(0.05)


@contextmanager
def supervised(cmd, abort_file, label):
    # The child has its own session, so Ctrl+C in the terminal reaches only
    # the supervisor. Reap the entire experiment on every abnormal exit.
    def interrupt(signum, frame):
        raise InterruptedError(f"guardian received signal {signum}")

    saved = {}
    proc = None
    pending_exc = None
    try:
        for sig in (signal.SIGTERM, signal.SIGHUP):
            saved[sig] = signal.signal(sig, interrupt)
        # Keep streamed token bytes separate from the structured diagnostic log.
        isolated = bool(os.environ.get("SLINGSHOT_ISOLATED"))
        proc = subprocess.Popen(cmd, stdout=None if isolated else subprocess.PIPE,
                                stderr=subprocess.PIPE if isolated else subprocess.STDOUT,
                                text=True, errors="replace", bufsize=1, start_new_session=True)
        yield proc, proc.stderr if isolated else proc.stdout
    except BaseException as exc:
        pending_exc = exc
        raise
    finally:
        # Mask termination signals during teardown so a second signal cannot
        # interrupt process-group reaping, abort recording, or handler restore.
        saved_int = signal.signal(signal.SIGINT, signal.SIG_IGN)
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        try:
            if proc is not None:
                kill_group(proc)
                proc.wait()
                for pipe in (proc.stdout, proc.stderr):
                    if pipe:
                        pipe.close()
            if pending_exc is not None:
                write_suite_abort(abort_file, {"label": label, "trip_reason": type(pending_exc).__name__})
        finally:
            signal.signal(signal.SIGINT, saved_int)
            for sig, handler in saved.items():
                signal.signal(sig, handler)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="replay")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--max-pkg-c", type=int, default=DEFAULT_MAX_PKG_C)
    ap.add_argument("--max-start-c", type=int, default=DEFAULT_MAX_START_C)
    ap.add_argument("--min-mem-mb", type=int, default=DEFAULT_MIN_MEM_MB)
    ap.add_argument("--max-sec", type=float, default=DEFAULT_MAX_SEC)
    ap.add_argument("--poll-s", type=float, default=DEFAULT_POLL_S)
    ap.add_argument("--therm-streak-limit", type=int, default=DEFAULT_THERM_STREAK)
    ap.add_argument("--swap-mibs-limit", type=float, default=DEFAULT_SWAP_MIBS)
    ap.add_argument("--swap-streak-limit", type=int, default=DEFAULT_SWAP_STREAK)
    ap.add_argument("--suite-abort-file", default=None)
    ap.add_argument("--replay-csv", default=None)
    ap.add_argument("--allow-warm", action="store_true")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    limit_err = validate_limits(args)
    if limit_err is not None:
        print(f"GUARD_LIMIT_REJECTED: {limit_err}", file=sys.stderr)
        return 2

    if args.suite_abort_file and Path(args.suite_abort_file).exists():
        print(f"GUARD_TRIP reason=suite_already_aborted sentinel={args.suite_abort_file}", file=sys.stderr)
        return 99

    if args.replay_csv:
        ev = GuardEvaluator(
            max_pkg_c=args.max_pkg_c,
            max_start_c=args.max_start_c,
            min_mem_mb=args.min_mem_mb,
            max_sec=args.max_sec,
            therm_streak_limit=args.therm_streak_limit,
            swap_mibs_limit=args.swap_mibs_limit,
            swap_streak_limit=args.swap_streak_limit,
        )
        res = replay_csv(args.replay_csv, ev)
        print(json.dumps(res, indent=2))
        return 99 if res["tripped"] else 0

    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        print("GUARD_ERROR: missing command", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{args.label}.telemetry.csv"
    log_path = out_dir / f"{args.label}.output.log"
    json_path = out_dir / f"{args.label}.guard.json"

    drm_gt, pkg_temp, fan_rpm = discover_sensors()
    cg_path = discover_cgroup_memory_events()
    if drm_gt is None or pkg_temp is None:
        reason = f"missing_critical_telemetry drm={drm_gt} pkg={pkg_temp}"
        write_suite_abort(args.suite_abort_file, {"label": args.label, "trip_reason": reason})
        print(f"GUARD_TRIP reason={reason}", file=sys.stderr)
        return 99

    base_hangs, _ = count_kernel_hangs()
    pin0, pout0 = rd_vmstat_swap()
    s0, pin0, pout0 = sample_system(drm_gt, pkg_temp, fan_rpm, pin0, pout0, cg_path)
    base_cg = s0.get("cg_events")

    ev = GuardEvaluator(
        max_pkg_c=args.max_pkg_c,
        max_start_c=args.max_start_c,
        min_mem_mb=args.min_mem_mb,
        max_sec=args.max_sec,
        therm_streak_limit=args.therm_streak_limit,
        swap_mibs_limit=args.swap_mibs_limit,
        swap_streak_limit=args.swap_streak_limit,
        base_cg_events=base_cg,
    )
    start_trip = ev.check_startup(s0, base_hangs) or pressure_trip(s0)
    if start_trip is not None:
        summary = {
            "label": args.label, "rc": 99, "tripped": True, "trip_reason": start_trip,
            "phase": "startup", "drm_gt": str(drm_gt), "pkg_sensor": str(pkg_temp),
            "cg_events_path": str(cg_path) if cg_path else "UNAVAIL",
            "pkg_c_start": s0["pkg_c"], "mem_avail_start_mb": s0["mem_avail_mb"],
            "swap_used_start_mb": s0["swap_used_mb"],
            "psi_mem_some_avg10": s0["psi_mem_some_avg10"],
        }
        json_path.write_text(json.dumps(summary, indent=2) + "\n")
        write_suite_abort(args.suite_abort_file, summary)
        print(f"GUARD_TRIP reason={start_trip}", file=sys.stderr)
        return 99

    stop_evt = threading.Event()
    trip_reason = {"val": None}
    t0 = time.monotonic()
    samples: List[dict] = []
    cur_pin, cur_pout = pin0, pout0
    new_hang_lines: List[str] = []
    cur_hangs = base_hangs

    with open(log_path, "w", buffering=1) as log_f, open(csv_path, "w", newline="") as csv_f, \
            supervised(cmd, args.suite_abort_file, args.label) as (proc, output):

        def reader():
            for line in output:
                log_f.write(line)
                sys.stderr.write(line)
                sys.stderr.flush()
                if BAD_OUT_RE.search(line) and trip_reason["val"] is None:
                    trip_reason["val"] = f"bad_output:{line.strip()[:120]}"
                    stop_evt.set()
                    kill_group(proc)

        def checked_reader():
            try:
                reader()
            except Exception as exc:
                trip_reason["val"] = f"reader_error:{type(exc).__name__}"
                stop_evt.set()
                kill_group(proc)

        rt = threading.Thread(target=checked_reader, daemon=True)
        rt.start()

        wr = csv.DictWriter(csv_f, fieldnames=TELEMETRY_FIELDS)
        wr.writeheader()
        last_jcheck = t0

        while proc.poll() is None and not stop_evt.is_set():
            now = time.monotonic()
            el = now - t0
            row, cur_pin, cur_pout = sample_system(drm_gt, pkg_temp, fan_rpm, cur_pin, cur_pout, cg_path)
            reason = ev.step(row, el) or pressure_trip(row)
            cg_cur = row.get("cg_events")
            out_row = {
                "elapsed_s": f"{el:.2f}",
                "pkg_c": row["pkg_c"], "fan_rpm": row["fan_rpm"],
                "gt_act": row["gt_act"], "gt_cur": row["gt_cur"],
                "th_pl1": row["th_pl1"], "th_pl2": row["th_pl2"], "th_pl4": row["th_pl4"],
                "th_therm": row["th_therm"], "th_prochot": row["th_prochot"], "th_status": row["th_status"],
                "mem_avail_mb": row["mem_avail_mb"], "mem_free_mb": row["mem_free_mb"],
                "swap_used_mb": row["swap_used_mb"],
                "pswpin_d": row["pswpin_d"], "pswpout_d": row["pswpout_d"],
                "swap_in_mibs": f"{ev.last_swap_in_mibs:.2f}",
                "swap_out_mibs": f"{ev.last_swap_out_mibs:.2f}",
                "pl1_uw": row["pl1_uw"], "pl2_uw": row["pl2_uw"],
                "cg_mem_current": row["cg_mem_current"],
                "cg_mem_anon": row["cg_mem_anon"],
                "cg_mem_file": row["cg_mem_file"],
                "cg_mem_shmem": row["cg_mem_shmem"],
                "cg_mem_swap_current": row["cg_mem_swap_current"],
                "cg_mem_high_d": (cg_cur.get("high", 0) - base_cg.get("high", 0)) if (cg_cur and base_cg) else -1,
                "cg_mem_max_d": (cg_cur.get("max", 0) - base_cg.get("max", 0)) if (cg_cur and base_cg) else -1,
                "cg_mem_oom_d": (cg_cur.get("oom", 0) - base_cg.get("oom", 0)) if (cg_cur and base_cg) else -1,
                "cg_mem_oom_kill_d": (cg_cur.get("oom_kill", 0) - base_cg.get("oom_kill", 0)) if (cg_cur and base_cg) else -1,
                "psi_mem_some_avg10": row["psi_mem_some_avg10"],
            }
            wr.writerow(out_row)
            csv_f.flush()
            samples.append(row)

            if reason is not None and trip_reason["val"] is None:
                trip_reason["val"] = reason

            if now - last_jcheck >= 2.0 and trip_reason["val"] is None:
                last_jcheck = now
                cur_hangs, tail = count_kernel_hangs()
                if cur_hangs < 0:
                    trip_reason["val"] = f"journalctl_unavailable@{el:.2f}s"
                elif cur_hangs > base_hangs:
                    new_hang_lines = tail
                    trip_reason["val"] = f"kernel_hang_reset_detected_delta={cur_hangs - base_hangs}"

            if trip_reason["val"] is not None:
                kill_group(proc)
                break
            time.sleep(args.poll_s)

        rc = proc.wait()
        rt.join(timeout=2.0)
        elapsed = time.monotonic() - t0

        cur_hangs, tail = count_kernel_hangs()
        if cur_hangs < 0 and trip_reason["val"] is None:
            trip_reason["val"] = "journalctl_unavailable_post_run"
        elif cur_hangs > base_hangs and trip_reason["val"] is None:
            new_hang_lines = tail
            trip_reason["val"] = f"kernel_hang_reset_post_run_delta={cur_hangs - base_hangs}"

    def col(k):
        return [r[k] for r in samples if isinstance(r.get(k), int) and r[k] >= 0]

    pkgs, acts, mems, sws = col("pkg_c"), col("gt_act"), col("mem_avail_mb"), col("swap_used_mb")
    pl1_cnt = sum(1 for r in samples if r["th_pl1"] == 1)
    th_cnt = sum(1 for r in samples if r["th_therm"] == 1)
    n_s = max(1, len(samples))

    summary = {
        "label": args.label, "rc": rc, "tripped": trip_reason["val"] is not None,
        "trip_reason": trip_reason["val"], "elapsed_s": round(elapsed, 2),
        "drm_gt": str(drm_gt), "pkg_sensor": str(pkg_temp),
        "cg_events_path": str(cg_path) if cg_path else "UNAVAIL",
        "page_size": ev.page_size,
        "samples": len(samples),
        "pkg_c_start": s0["pkg_c"],
        "pkg_c_min": min(pkgs) if pkgs else -1,
        "pkg_c_max": max(pkgs) if pkgs else -1,
        "gt_act_max": max(acts) if acts else -1,
        "gt_act_mean": round(sum(acts) / len(acts), 1) if acts else -1,
        "th_pl1_frac": round(pl1_cnt / n_s, 3),
        "th_therm_frac": round(th_cnt / n_s, 3),
        "mem_avail_min_mb": min(mems) if mems else -1,
        "swap_used_max_mb": max(sws) if sws else -1,
        "pswpin_total": sum(r["pswpin_d"] for r in samples if r["pswpin_d"] >= 0),
        "pswpout_total": sum(r["pswpout_d"] for r in samples if r["pswpout_d"] >= 0),
        "new_kernel_hangs": max(0, cur_hangs - base_hangs) if cur_hangs >= 0 else -1,
        "hang_tail": new_hang_lines,
        "csv": str(csv_path), "log": str(log_path),
    }
    json_path.write_text(json.dumps(summary, indent=2) + "\n")
    if trip_reason["val"] is not None or rc != 0:
        write_suite_abort(args.suite_abort_file, summary)
    print(f"GUARD_SUMMARY {json.dumps(summary)}", file=sys.stderr)
    if trip_reason["val"] is not None:
        return 99
    return rc


if __name__ == "__main__":
    sys.exit(main())
