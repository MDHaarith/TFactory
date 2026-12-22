"""Run one bounded local greedy diagnostic. Without --run, only inspect readiness."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import gpu_guard as guard

HERE = Path(__file__).resolve().parent
ROOT = Path.home() / ".cache/q4xe"
LAB = ROOT / "slingshot_lab_build"
MODEL = Path.home() / "models/qwen4-q2k"
STOP = LAB / "suite.abort"


def readiness():
    if STOP.exists():
        return f"previous failure requires review: {STOP}"
    state = subprocess.check_output(
        ["systemctl", "--user", "show", "qwen4-gpu.service", "-p", "ActiveState", "--value"],
        text=True, timeout=3).strip()
    if state != "inactive":
        return f"production service state: {state}"
    for path in Path("/proc").glob("[0-9]*/comm"):
        name = guard.rd_str(path)
        if name.startswith(("deep_decode", "dflash2_bench", "ver_bench", "xe_chat")):
            return f"another lab worker: {name}"
        if name == "llama-server":
            rss = guard.rd_str(path.parent / "statm").split()
            if not rss or int(rss[1]) * os.sysconf("SC_PAGE_SIZE") > 128 * 1024**2:
                return "another server is resident"
    avail, _ = guard.rd_meminfo()
    # Service soft budget plus 2 GiB for concurrent system demand.
    if avail < 16384:
        return f"available memory {avail} MiB below 16384 MiB start reserve"
    free = guard.rd_mem_free_mb()
    # Fast shmem allocation triggered direct reclaim when MemFree=1226 MiB;
    # require >= 12288 MiB actual MemFree (fails closed if missing/-1).
    if free < 0:
        return "free memory missing or unreadable"
    if free < 12288:
        return f"free memory {free} MiB below 12288 MiB start reserve"
    if not guard.valid_psi_avg10(guard.rd_psi_mem_some_avg10()):
        return "missing or invalid PSI"
    drm, pkg, fan = guard.discover_sensors()
    start = guard.rd_vmstat_swap()
    row, _, _ = guard.sample_system(drm, pkg, fan, *start, guard.discover_cgroup_memory_events())
    return guard.GuardEvaluator().check_startup(row, guard.count_kernel_hangs()[0])


def check_o_direct(paths):
    if not hasattr(os, "O_DIRECT"):
        return "O_DIRECT is not supported on this platform"
    flags = os.O_RDONLY | os.O_DIRECT
    for path in paths:
        try:
            fd = os.open(path, flags)
        except OSError as exc:
            return f"O_DIRECT unsupported for {path}: {exc.strerror or exc}"
        os.close(fd)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--prompt", choices=["ord1","ord2","ord3","ord4","code_nr"], default="ord1")
    parser.add_argument("--width", type=int, choices=range(1,9), default=1)
    parser.add_argument("--count", type=int, choices=range(1,129), metavar="1..128", default=24)
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--bounded-load", action="store_true")
    parser.add_argument("--qsa-rows", action="store_true", help="enable DEEP_QSA_ROWS=1 for Vulkan top_k_rows (no mask_opt)")
    parser.add_argument("--serial-diag", action="store_true", help="retain V3 serial diagnostic settings (width 1 only)")
    parser.add_argument("--w6", action="store_true", help="experimental Q4 projection")
    parser.add_argument("--q3-short", action="store_true", help="experimental short-batch Q3 grouped projection")
    parser.add_argument("--draft", type=Path, help="override DFlash2 draft GGUF path")
    parser.add_argument("--tiny-draft", type=Path, help="path to tiny draft model file (width 2..8)")
    parser.add_argument("--min-prob", type=float, default=None, help="tiny draft minimum probability in [0, 1] (default 0.65)")
    parser.add_argument("--gold", type=Path, help="serial token file; otherwise run paired control for speculation")
    args = parser.parse_args()
    if args.min_prob is not None:
        if args.tiny_draft is None:
            parser.error("--min-prob requires --tiny-draft")
        if not math.isfinite(args.min_prob) or not (0.0 <= args.min_prob <= 1.0):
            parser.error("--min-prob must be finite and in [0, 1]")
    if args.tiny_draft is not None:
        if args.width < 2 or args.width > 8:
            parser.error("--tiny-draft requires width 2..8")
        if args.adaptive:
            parser.error("--tiny-draft is mutually exclusive with --adaptive")
        if args.serial_diag:
            parser.error("--tiny-draft is mutually exclusive with --serial-diag")
    if args.adaptive and args.width == 1 or args.w6 and args.width not in (5,6) or args.serial_diag and args.width != 1:
        parser.error("adaptive requires width > 1, w6 requires width 5 or 6, serial-diag requires width 1")
    shards = [MODEL / f"Qwen4-35B-A3B-Q2_K-0000{i}-of-00003.gguf" for i in (1,2,3)]
    prompt = ROOT / "p1" / f"df2_chat_{args.prompt}.txt"
    target_files = [*shards, MODEL / "ple-Qwen4-35B-A3B-Q4_0.gguf"]
    if args.draft is not None and args.tiny_draft is not None:
        parser.error("--draft is mutually exclusive with --tiny-draft")
    if args.tiny_draft is not None:
        tiny_draft_path = args.tiny_draft.resolve()
        model_files = target_files
        draft_arg = tiny_draft_path
    else:
        draft = args.draft.resolve() if args.draft is not None else Path.home() / "models/dflash2-qwen4/dflash2-qwen4-q8_0-attn.gguf"
        model_files = [*target_files, draft]
        draft_arg = draft
    backend = ROOT / "slingshot_llama/build/bin"
    xe_libs = ROOT / "deepbuild/xe"
    executable = LAB / "xe_chat"
    files = [executable, backend, *target_files, draft_arg, prompt]
    shaders = dict(Q2GRP="q2_slm_r16_m2_fm0", Q3GRP="q3_slm_r16_m2", Q2V="q2_ver_shx2_r8",
                   Q2V_SM="q2_vsm_v4_r8s4", Q3V="q3_ver_v3",
                   Q3V_SM="q3_vsm_v4_r4s4", Q4V="q4_ver_v4", Q6V="q6_ver_v3",
                   TOPK_MOE="topk_moe_1r16")
    if args.width > 4:
        shaders.update(Q2V="q2_ver_shx2_nt8", Q4V="q4_ver_v4_nt8_r16", Q6V="q6_ver_v3_nt8")
    else:
        shaders["Q2V_K256"] = "q2_ver_k256_r32"
    spv = {k: ROOT / "deep" / (v + ".spv") for k,v in shaders.items()}
    if args.w6:
        spv["Q4V"] = HERE / "projection/q4_ver_v3_w6.spv"
    q3grp_v = spv["Q3GRP"]
    if args.q3_short:
        spv["Q3GRP"] = HERE / "projection/q3_short.spv"
    stream_dir = LAB / "stream"
    stream_lib = stream_dir / "libllama.so.1"
    qsa_spv = [ROOT / "deep" / f"top_k_rows_{t}.spv" for t in ("i32", "f16", "f32")]
    for path in [*files, *spv.values(), *([args.gold] if args.gold else []),
                 *([stream_lib] if args.bounded_load else []),
                 *(qsa_spv if args.qsa_rows else []),
                 *([q3grp_v] if args.q3_short else [])]:
        if not path.exists():
            parser.error(f"missing {path}")
    reason = readiness()
    if reason:
        print("BLOCKED:", reason, file=sys.stderr)
        return 99
    reason = check_o_direct(model_files)
    if reason:
        print("BLOCKED:", reason, file=sys.stderr)
        return 99
    if not args.run:
        print("Preflight passed. No model loaded.")
        return 0
    out = LAB / f"{args.prompt}-b{args.width}-{time.time_ns()}"
    out.mkdir(mode=0o700)
    env = {k:v for k,v in os.environ.items() if not k.startswith(
        ("DEEP_", "GGML_", "LLAMA_", "SLINGSHOT_", "LD_", "VK_"))}
    settings = dict(NORM=1, FAST3=1, VERIFY=1, PREFILL_NORM=1, GRP_ID=1,
                    Q2_ROWS=32, Q2GRP_SG=8, Q3_ROWS=32, Q3GRP_SG=8, STRICT=1, CHUNK=128, RS_SEQ=7, FA_FP32=1,
                    GRP_VER=1, SMART_VER=1, MATCH_Q2GO=1, Q2V_HC=1,
                    Q2V_ROWS=16 if args.width > 4 else 8, Q2V_SG=8,
                    Q2V_SM_ROWS=8, Q2V_SM_SG=8, Q3V_SG=16, Q3V_SM_ROWS=4, Q3V_SM_SG=8,
                    Q4V_ROWS=16, Q4V_SG=8, Q4V_WIDE_K=1, Q6V_SG=16, CTX=4096, QUIET=1, DFLASH_TRACE=1,
                    OUT_TOKS=out/"tokens.txt", **spv)
    if args.width <= 4:
        settings.update(Q2V_K256_ROWS=32, Q2V_K256_SG=8)
    if args.width == 1:
        if args.serial_diag:
            settings.update(SERIAL_DIAG=1, TAP_MODE="attn_input")
        else:
            settings["RS_SEQ"] = 0
    if args.gold:
        settings.update(GOLD=args.gold.resolve(), REQUIRE_GOLD=1)
    if args.qsa_rows:
        settings["QSA_ROWS"] = 1
    if args.q3_short:
        settings.update(Q3GRP_V=q3grp_v, Q3_ROWS=16, Q3_ROWS_V=32, Q3GRP_V_SG=8, Q3GRP_SG=0)
    if args.adaptive:
        env["SLINGSHOT_ADAPTIVE"]="1"
    if args.tiny_draft is not None:
        min_prob = 0.65 if args.min_prob is None else args.min_prob
        env["SLINGSHOT_TINY_DRAFT"] = str(tiny_draft_path)
        env["SLINGSHOT_MIN_PROB"] = str(min_prob)
    env.update({"DEEP_"+k:str(v) for k,v in settings.items()})
    ld_library_path = f"{backend}:{xe_libs}"
    if args.bounded_load:
        ld_library_path = f"{stream_dir}:{ld_library_path}"
        env.update(
            SLINGSHOT_STREAM_ENABLE="1",
            SLINGSHOT_STREAM_PATHS=":".join(str(p.resolve()) for p in shards),
            SLINGSHOT_STREAM_MIN_FREE_MIB="3072",
            SLINGSHOT_STREAM_CHUNK_BYTES="4194304",
        )
    env.update(GGML_VK_MAX_NODES_PER_SUBMIT="100",
               SLINGSHOT_ISOLATED="1", SLINGSHOT_STREAM="1",
               LD_LIBRARY_PATH=ld_library_path)
    if args.tiny_draft is None:
        env["LLAMA_DFLASH2_SKIP_ANCHOR"] = "1"
        env["LLAMA_DFLASH2_FAST_D2T"] = "1"
    command = ["systemd-run","--user","--scope","--unit=slingshot-xe-lab",
               "-p","MemoryHigh=16G","-p","MemoryMax=17G","-p","MemorySwapMax=128M",
               sys.executable,"-B",HERE/"gpu_guard.py","--max-sec","60","--min-mem-mb","2048",
               "--label","chat","--out-dir",out,"--suite-abort-file",STOP,"--",
               *files,str(args.count),str(args.width-1)]
    print("Evidence:",out,flush=True)
    return subprocess.run(command,env=env,check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
