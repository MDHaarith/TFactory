"""Assemble the standalone 20,000-config RSI + Intelligence Kaggle GPU job."""
import json
from pathlib import Path
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'build/kaggle-rsi20k'
CACHE = Path.home() / '.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots'
TOK = Tokenizer.from_file(str(next(CACHE.glob('*/tokenizer.json'))))


def encode_chat(user_msg, assistant_prefix=''):
    text = (f'<|im_start|>user\n{user_msg}<|im_end|>\n'
            f'<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant_prefix}')
    return TOK.encode(text, add_special_tokens=False).ids


def build_stage2(suite):
    # 1. Python coding (20 HumanEval + 3 Iris tasks)
    py_tasks = []
    for r in suite['humaneval']:
        py_tasks.append({
            'id': r['task_id'],
            'entry_point': r['entry_point'],
            'prefix_code': r['prompt'],
            'test': r['test'],
            'ids': encode_chat(f"Complete the following Python function. Output only code.\n{r['prompt']}", r['prompt']),
        })
    iris_py = [
        ('unique', 'unique(xs) returns a list with duplicate integers removed in first occurrence order. Do not modify xs.',
         'def check(fn):\n    assert fn([]) == []\n    assert fn([3,1,3,2]) == [3,1,2]\n    assert fn([-1,0,-1]) == [-1,0]\n'),
        ('longest', 'longest(words) returns the first longest string or an empty string for an empty list.',
         'def check(fn):\n    assert fn([]) == ""\n    assert fn(["a","b"]) == "a"\n    assert fn(["cat","elephant","bear"]) == "elephant"\n'),
        ('rotate', 'rotate(xs, k) returns a list of integers rotated right by k places. Handle empty lists, negative k, and k greater than the length.',
         'def check(fn):\n    assert fn([], 1) == []\n    assert fn([1,2,3], 1) == [3,1,2]\n    assert fn([1,2,3], -1) == [2,3,1]\n    assert fn([0,1], 3) == [1,0]\n'),
    ]
    for name, desc, test_src in iris_py:
        py_tasks.append({
            'id': f'iris_{name}',
            'entry_point': name,
            'prefix_code': '',
            'test': test_src,
            'ids': encode_chat(f'Write only one Python function. No imports, no explanation or examples. {desc}'),
        })

    # 2. BFCL Tool Calling (28 tasks)
    bfcl_tasks = []
    for case in suite['bfcl']:
        tools_json = json.dumps(case['tools'])
        msg = (
            "You are a helpful assistant with access to these tools:\n<tools>\n"
            f"{tools_json}\n</tools>\n"
            "If a tool is needed, respond ONLY with <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>. "
            "If no tool is relevant, explain that no available tool applies.\n\n"
            f"User: {case['prompt']}"
        )
        bfcl_tasks.append({'id': case['id'], 'ids': encode_chat(msg)})

    # 3. Stack Overflow real developer coding questions (18 tasks)
    so_tasks = []
    for item in suite['stackoverflow']:
        msg = (f"Answer this Stack Overflow {item['tag']} question concisely with working code:\n"
               f"{item['question'][:600]}")
        so_tasks.append({'id': item['id'], 'ids': encode_chat(msg)})

    # 4. QA / Math / JSON (6 tasks)
    qa_tasks = [
        {'id': 'qa0', 'kind': 'str', 'ans': '221', 'ids': encode_chat('What is 17 times 13? Reply with the number only.')},
        {'id': 'qa1', 'kind': 'str', 'ans': 'tokyo', 'ids': encode_chat('Name the capital of Japan. One word only.')},
        {'id': 'qa2', 'kind': 'str', 'ans': 'tenalp', 'ids': encode_chat('Reverse the letters in planet. One word only.')},
        {'id': 'qa3', 'kind': 'json', 'ans': {'answer': 7}, 'ids': encode_chat('Return only a JSON object with the key answer and the integer seven as its value.')},
        {'id': 'qa4', 'kind': 'str', 'ans': '42', 'ids': encode_chat('What is 6 times 7? Reply with the number only.')},
        {'id': 'qa5', 'kind': 'str', 'ans': 'paris', 'ids': encode_chat('What is the capital of France? One word only.')},
    ]
    return {'python': py_tasks, 'bfcl': bfcl_tasks, 'stackoverflow': so_tasks, 'qa': qa_tasks}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / 'kaggle_pruning/manifest.json').read_text())
    meta = {'sha': manifest['sha'], 'tensors': manifest['tensors']}
    suite = json.loads((HERE / 'eval_suite.json').read_text())
    eval_data = {
        'screen_prompts': suite['screen_prompts'],
        'bfcl': suite['bfcl'],
        'stackoverflow': suite['stackoverflow'],
        'stage2': build_stage2(suite),
    }

    src = (HERE / 'sweep_20k.py').read_text()
    assert src.count('META = None  # replaced by package_20k.py') == 1
    assert src.count('EVAL = None  # replaced by package_20k.py') == 1
    src = src.replace('META = None  # replaced by package_20k.py', 'META = ' + repr(meta))
    src = src.replace('EVAL = None  # replaced by package_20k.py', 'EVAL = ' + repr(eval_data))
    compile(src, 'screen_20k.py', 'exec')
    (OUT / 'screen_20k.py').write_text(src)
    (OUT / 'kernel-metadata.json').write_text(json.dumps({
        'id': 'mdhaarith/tfactory-q8-rsi-20000-intelligence',
        'title': 'TFactory Q8 RSI 20000 Intelligence',
        'code_file': 'screen_20k.py',
        'language': 'python',
        'kernel_type': 'script',
        'is_private': True,
        'enable_gpu': True,
        'enable_internet': True,
        'enable_tpu': False,
        'dataset_sources': ['mdhaarith/tfactory-qwen35-q8-gpu-calibration-7022eb55'],
        'competition_sources': [],
        'kernel_sources': [],
        'model_sources': [],
    }, indent=2))
    print('Packaged', OUT / 'screen_20k.py', 'bytes:', (OUT / 'screen_20k.py').stat().st_size)


if __name__ == '__main__':
    main()
