"""Run one isolated Qwen4 profile while the main Qwen4 service is stopped."""
import argparse
import hashlib
import json
import signal
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.request

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("backend", type=Path, help="directory containing libggml-vulkan.so.1")
parser.add_argument("--gdn", action="store_true")
parser.add_argument("--draft", type=int, default=0, help="maximum prompt-lookup draft length")
parser.add_argument("--match", type=int, default=4)
parser.add_argument("--tokens", type=int, default=48)
parser.add_argument("--reverse", action="store_true")
args = parser.parse_args()
if args.draft and args.draft < args.match:
    parser.error("ngram-simple requires draft >= match")
if subprocess.run(["systemctl", "--user", "is-active", "--quiet", "qwen4-gpu"]).returncode == 0:
    parser.error("qwen4-gpu is still running")
home = Path.home()
runtime = home / ".local/src/llama.cpp/build/bin"
plugin = home / ".local/share/tfactory-siri"
models = home / "models/qwen4-q2k"
backend = args.backend.resolve(strict=True)
(backend / "libggml-vulkan.so.1").resolve(strict=True)
unit = "q4xe-test"
url = "http://127.0.0.1:18095/"
cmd = ["systemd-run", "--user", "--collect", "--unit", unit,
       "-p", "MemoryHigh=14G", "-p", "MemoryMax=15G", "-p", "MemorySwapMax=128M",
       "-p", "RuntimeMaxSec=10min",
       f"--setenv=LD_LIBRARY_PATH={backend}:{plugin}:{runtime}",
       f"--setenv=GGML_BACKEND_PATH={plugin}/vulkan-backend.so", "--setenv=TF_XE_TRACE=1"]
if args.gdn:
    cmd.append("--setenv=TF_XE_QWEN4_GDN=1")
cmd += [str(runtime / "llama-server"), "-m", str(next(models.glob("Qwen4*00001*.gguf"))),
        "--ple", str(next(models.glob("ple-*.gguf"))), "--device", "Vulkan0", "-ngl", "99",
        "--fit", "off", "--load-mode", "mmap", "--lazy-mode", "on", "-fa", "on",
        "-c", "4096", "-np", "1", "-b", "128", "-ub", "64", "-t", "1", "-tb", "4",
        "--poll", "0", "--poll-batch", "0", "--reasoning", "off", "-lv", "4",
        "--host", "127.0.0.1", "--port", "18095", "--cors-origins", "localhost", "--no-ui"]
if args.draft:
    cmd += ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", str(args.match),
            "--spec-ngram-simple-size-m", str(args.draft)]

def request(path, data=None):
    req = urllib.request.Request(url + path, json.dumps(data).encode() if data else None,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as response:
        return json.load(response)

cases = [
    ("prose", "Here are ten practical ways to conserve water at home, with an explanation for each:\n1."),
    ("repeat", "Repeat this line exactly ten times:\n" + "The red fox ran across the meadow and disappeared into the forest.\n" * 3),
]
def interrupted(signum, frame):
    raise SystemExit(128 + signum)

signal.signal(signal.SIGTERM, interrupted)
signal.signal(signal.SIGHUP, interrupted)
subprocess.run(cmd, check=True)
try:
    for attempt in range(100):
        try:
            if request("health").get("status") == "ok":
                break
        except urllib.error.URLError:
            if subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit]).returncode:
                raise RuntimeError("test server exited; inspect journalctl --user -u " + unit)
        time.sleep(1)
    else:
        raise TimeoutError("model load")
    print("speculative:", request("slots")[0].get("speculative"), flush=True)
    for name, prompt in reversed(cases) if args.reverse else cases:
        temp = int(Path("/sys/class/thermal/thermal_zone4/temp").read_text()) / 1000
        result = request("completion", dict(prompt=prompt, temperature=0, seed=42,
                         n_predict=args.tokens, cache_prompt=False, ignore_eos=True, return_tokens=True))
        tokens = result.get("tokens") or result["content"]
        print(json.dumps(dict(case=name, start_C=temp, timings=result["timings"],
                              digest=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                              output=tokens)), flush=True)
finally:
    subprocess.run(["systemctl", "--user", "stop", unit], check=False)
