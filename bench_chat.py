"""Measure real follow-up turns in a single TFactory CLI session per seed."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time

CASES = {
    137: ["I get distracted working at home. What would you try first and why?",
          "What if I share my room with someone who takes calls?"],
    271: ["Tell me about a strange place you would like to explore and why.",
          "What's something unexpected I might see there?"],
    811: ["I want to reconnect with an old friend but feel awkward. Any ideas?",
          "How could I put that into a casual text without sounding formal?"],
    479: ["What's a useful way to spend an hour with no internet and no money?",
          "How would you change that for a rainy day?"],
}
ROOT = Path(__file__).resolve().parent


def metric(path):
    try:
        return int(Path(path).read_text())
    except (OSError, ValueError):
        return None


def run(seed, prompts, directory, limit, extra):
    if not prompts or any(not line.strip() or line.lstrip().startswith('/') or '\n' in line for line in prompts):
        raise ValueError("Use one non-command prompt per line")
    directory.mkdir(parents=True, exist_ok=True)
    base = directory / str(seed)
    command = [str(ROOT / 'build/tfactory'), 'chat', '--conversation', '--simple-io',
               '--seed', str(seed), '-n', str(limit), *extra]
    temp = '/sys/class/thermal/thermal_zone4/temp'
    for _ in range(25):
        if (metric(temp) or 0) <= 67000:
            break
        time.sleep(1)
    readings = []
    with base.with_suffix('.out').open('w') as out, base.with_suffix('.err').open('w') as err:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=out, stderr=err, text=True) as proc:
            proc.stdin.write('\n'.join([*prompts, '/exit', '']))
            proc.stdin.close()
            while proc.poll() is None:
                readings.append([time.monotonic(), metric(temp),
                                 metric('/sys/class/drm/card1/gt/gt0/throttle_reason_pl1'),
                                 metric('/sys/class/powercap/intel-rapl-mmio:0/constraint_0_power_limit_uw')])
                time.sleep(.2)
            if proc.returncode:
                raise RuntimeError(f"CLI failed, see {base}.err")
    output = base.with_suffix('.out').read_text()
    speeds = [float(x) for x in re.findall(r'\[ Prompt: [\d.]+ t/s \| Generation: ([\d.]+) t/s \]', output)]
    if len(speeds) != len(prompts):
        raise RuntimeError(f"Missing turn timings in {base}.out")
    report = dict(command=command, prompts=prompts, generation_tps=speeds,
                  session_seconds=time.monotonic() - readings[0][0] if readings else None,
                  columns=['monotonic_s','package_mC','pl1_active','limit_uW'], samples=readings)
    base.with_suffix('.json').write_text(json.dumps(report, indent=2))
    print(seed, speeds, 'PL1 samples', sum(r[2] == 1 for r in readings), '/', len(readings), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--seed', type=int, action='append',
                        help='Select a built-in case (137, 271, 811, 479) or any seed with --prompts')
    parser.add_argument('--prompts', type=Path, help='Plain text, one turn per line')
    parser.add_argument('--limit', type=int, default=192)
    args, extra = parser.parse_known_args()
    if args.limit <= 0:
        parser.error("Use a positive per-turn generation limit")
    if not args.prompts and any(seed not in CASES for seed in args.seed or []):
        parser.error("Custom seeds require --prompts")
    for seed in args.seed or CASES:
        prompts = args.prompts.read_text().splitlines() if args.prompts else CASES[seed]
        run(seed, prompts, args.directory, args.limit, extra)
