"""Bounded, replayable search for Iris Xe Q8 FFN pruning settings."""
import argparse
import fcntl
import getpass
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
BIN = ROOT / 'build/tfactory'
MODEL = Path.home() / 'models/Qwen3.5-0.8B-Q8_0.gguf'
STATE = ROOT / 'build/rsi'
PROVIDERS = {
    'deepseek': ('api.deepseek.com', '/chat/completions', 'DEEPSEEK_API_KEY'),
    'opencode-go': ('opencode.ai', '/inference/go/openai/v1/chat/completions', 'OPENCODE_GO_API_KEY'),
}
CASES = [
    (137, ['I get distracted working at home. What would you try first and why?',
           'What if I share my room with someone who takes calls?']),
    (811, ['I want to reconnect with an old friend but feel awkward. Any ideas?',
           'How could I put that into a casual text without sounding formal?']),
]
CHECK = 'The capital of Japan is'
KEY = 'TF_XE_PRUNE_PERMILLE'


def threshold(value):
    if type(value) is not int or not 0 <= value <= 500:
        raise ValueError('Threshold must be an integer from 0 to 500')
    return value


def environment(level):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('TF_', 'TFACTORY_', 'LLAMA_ARG_'))
           and k not in {p[2] for p in PROVIDERS.values()}}
    if threshold(level):
        env[KEY] = str(level)
    return env


def fingerprint():
    h = hashlib.sha256()
    for path in (BIN, BIN.parent / 'xe/libggml-vulkan.so.1',
                 BIN.parent / 'xe/libllama-common.so.1', MODEL, Path(__file__)):
        st = path.stat()
        h.update(f'{path}:{st.st_size}:{st.st_mtime_ns}:{st.st_ino}'.encode())
    return h.hexdigest()


def load():
    version = fingerprint()
    path = STATE / 'state.json'
    if path.exists():
        data = json.loads(path.read_text())
        if data['version'] == version:
            threshold(data['active'])
            return data
    return dict(version=version, active=0, history=[], previous=[])


def save(data):
    if fingerprint() != data['version']:
        raise RuntimeError('Build or model changed during trial; refusing promotion')
    with tempfile.NamedTemporaryFile(dir=STATE, mode='w', delete=False) as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, STATE / 'state.json')


def suggest_local(data):
    tried = {t['candidate'] for t in data['history']} | {0, data['active']}
    best = data['active']
    if not data['history']:
        return 50
    last = data['history'][-1]
    # Narrow the search after a quality failure. Increase sparsity after
    # a valid but slow trial. Each generation learns from earlier attempts.
    x = last['candidate']
    aim = (best + x) // 2 if last['result'] == 'quality' else x + max(10, x // 2)
    remaining = set(range(1, 501)) - tried
    if not remaining:
        raise ValueError('All thresholds tested for this build')
    return min(remaining, key=lambda n: (abs(n - aim), n))


def suggest_remote(data, provider, model, secret):
    host, path, _ = PROVIDERS[provider]
    metrics = [{k: row[k] for k in ('candidate', 'result', 'gain') if k in row}
               for row in data['history'][-24:]]
    payload = dict(model=model, messages=[
        dict(role='system', content='Optimize inference speed with unchanged quality. Return ONLY JSON {"threshold":integer}. Pick one untried integer 1..500. Higher discards more FFN blocks. Reduce after quality failure. Gain is fractional speed improvement.'),
        dict(role='user', content=json.dumps(dict(active=data['active'], history=metrics)))])
    conn = http.client.HTTPSConnection(host, timeout=45)
    try:
        conn.request('POST', path, body=json.dumps(payload),
                     headers={'Authorization': 'Bearer ' + secret, 'Content-Type': 'application/json'})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f'{provider} HTTP {response.status}; check model, key and quota')
        message = json.loads(response.read(262144))['choices'][0]['message']['content']
        choice = json.loads(message)
        if not isinstance(choice, dict) or set(choice) != {'threshold'}:
            raise ValueError('Invalid optimizer proposal')
        n = threshold(choice['threshold'])
        if not n or n == data['active'] or any(t['candidate'] == n for t in data['history']):
            raise ValueError('Provider returned zero or an already tested threshold')
        return n
    finally:
        conn.close()


def run(level, argv, text=None):
    result = subprocess.run([str(BIN), *argv], input=text, text=True,
                            capture_output=True, timeout=180, env=environment(level))
    if result.returncode:
        if 'Logit check failed' in result.stderr:
            raise QualityError('CPU logit cosine below 0.99')
        raise RuntimeError(f'Inference exited {result.returncode}: {result.stderr[-350:]}')
    return result


class QualityError(Exception):
    pass


def check(level):
    result = run(level, ['--model', str(MODEL), '--check', '--tokens', '8', CHECK])
    if level and 'active FFN pruning pipeline' not in result.stderr:
        raise RuntimeError('No evidence that Xe pruning dispatched')
    scores = re.findall(r'Logit cosine ([\d.]+) \| CPU top (\d+) \| Xe top (\d+)', result.stderr)
    if len(scores) < 3 or any(float(c) < .99 or a != b for c, a, b in scores):
        raise QualityError('CPU reference and Vulkan top tokens diverged or missing checks')
    return min(float(c) for c, _, _ in scores)


def read(name):
    return int(Path('/sys/class/' + name).read_text())


def cool():
    for _ in range(60):
        temp = read('thermal/thermal_zone4/temp')
        if temp <= 68000:
            return temp
        time.sleep(1)
    raise RuntimeError('Package did not cool below 68 C; trial stopped')


def replay(level, case):
    seed, prompts = case
    start = cool()
    limit = 'powercap/intel-rapl-mmio:0/constraint_0_power_limit_uw'
    power = read(limit)
    result = run(level, ['chat', '--conversation', '--simple-io', '--seed', str(seed), '-n', '96'],
                 '\n'.join([*prompts, '/exit', '']))
    pattern = r'\[ Prompt: [\d.]+ t/s \| Generation: ([\d.]+) t/s \]'
    rates = [float(n) for n in re.findall(pattern, result.stdout)]
    if len(rates) != len(prompts) or min(rates) <= 0:
        raise RuntimeError('Invalid CLI timings')
    answer = result.stdout.split('/glob <pattern>', 1)[-1]
    digest = hashlib.sha256(re.sub(pattern, '', answer).encode()).hexdigest()
    return dict(seed=seed, rates=rates, digest=digest, start=start, power=power, end_power=read(limit))


def trial(data, candidate):
    candidate = threshold(candidate)
    if not candidate or candidate == data['active']:
        raise ValueError('Candidate must be positive and different from active')
    row = dict(candidate=candidate, baseline=data['active'], result='quality', pairs=[])
    try:
        cool()
        row['cosine'] = check(candidate)
        for index, case in enumerate(CASES):
            # Reverse order on the second conversation to limit thermal bias.
            order = [data['active'], candidate]
            if index:
                order.reverse()
            results = {n: replay(n, case) for n in order}
            a, b = results[data['active']], results[candidate]
            row['pairs'].append([a, b])
            if a['digest'] != b['digest']:
                raise QualityError('Fixed-seed conversation changed')
            if (len({a['power'], a['end_power'], b['power'], b['end_power']}) != 1
                    or abs(a['start'] - b['start']) > 5000):
                row['result'] = 'conditions'
                return row
        ratios = [statistics.mean(b['rates']) / statistics.mean(a['rates']) for a,b in row['pairs']]
        row['gain'] = round(statistics.mean(ratios) - 1, 5)
        row['result'] = 'accepted' if min(ratios) >= 1.05 else 'speed'
    except QualityError as error:
        row['reason'] = str(error)
    return row


def record(data, row):
    if row['result'] == 'accepted':
        data['previous'].append(data['active'])
        data['active'] = threshold(row['candidate'])
    data['history'].append(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    tune = sub.add_parser('tune', help='Evaluate candidates and promote repeatable wins')
    tune.add_argument('--rounds', type=int, default=2, choices=range(1, 21))
    tune.add_argument('--provider', choices=['local', *PROVIDERS], default='local')
    tune.add_argument('--api-model', help='Provider model ID, required for remote proposals')
    for action in ['status', 'rollback', 'reset', 'chat', 'serve']:
        sub.add_parser(action)
    args = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    if args.action in ('chat', 'serve'):
        level = load()['active']
        print(f'FFN threshold {level}/1000 (0 is dense)', flush=True)
        os.execve(BIN, [str(BIN), args.action, '--conversation'], environment(level))
    if args.action == 'status':
        print(json.dumps(load(), indent=2))
        return
    with (STATE / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data = load()
        if args.action in ('reset', 'rollback'):
            if args.action == 'reset':
                data.update(active=0, previous=[])
            else:
                data['active'] = threshold(data['previous'].pop()) if data['previous'] else 0
            save(data)
            print('Active threshold:', data['active'])
            return
        remote = args.provider != 'local'
        if remote:
            if not args.api_model:
                parser.error('Provide --api-model for a remote proposer')
            secret = os.getenv(PROVIDERS[args.provider][2]) or getpass.getpass('Provider API key: ')
            if not secret:
                parser.error('Missing API key')
        cool()
        print('Dense CPU/Vulkan check:', check(0), flush=True)
        for _ in range(args.rounds):
            n = suggest_remote(data, args.provider, args.api_model, secret) if remote else suggest_local(data)
            print(f'Testing threshold {n}/1000', flush=True)
            row = trial(data, n)
            record(data, row)
            save(data)
            print(json.dumps(row), flush=True)
        print('Active threshold:', data['active'])


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, IndexError, TypeError,
            http.client.HTTPException, subprocess.TimeoutExpired, QualityError) as exc:
        sys.exit(f'RSI stopped: {exc}')
