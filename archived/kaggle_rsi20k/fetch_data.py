"""Fetch real Stack Overflow, BFCL tool-calling, and HumanEval coding data."""
import gzip
import html
import json
import re
import urllib.request
from pathlib import Path
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

OUT = Path(__file__).resolve().parent
CACHE = Path.home() / '.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots'
TOK = Tokenizer.from_file(str(next(CACHE.glob('*/tokenizer.json'))))


def clean_html(text):
    text = re.sub(r'<pre><code>(.*?)</code></pre>', r'\n```\n\1\n```\n', text, flags=re.S)
    text = re.sub(r'<code>(.*?)</code>', r'`\1`', text, flags=re.S)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = html.unescape(text)
    return re.sub(r'\n{3,}', '\n\n', re.sub(r'[ \t]+', ' ', text)).strip()


def fetch_stackoverflow():
    items = []
    for tag in ('python', 'javascript', 'sql', 'bash'):
        q_url = (f'https://api.stackexchange.com/2.3/questions?order=desc&sort=votes'
                 f'&tagged={tag}&accepted=True&site=stackoverflow&pagesize=8&filter=withbody')
        req = urllib.request.Request(q_url, headers={'User-Agent': 'TFactoryEval/1.0'})
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = gzip.decompress(r.read()) if r.info().get('Content-Encoding') == 'gzip' else r.read()
        qs = json.loads(raw).get('items', [])
        ans_ids = [str(q['accepted_answer_id']) for q in qs if 'accepted_answer_id' in q]
        if not ans_ids:
            continue
        a_url = (f'https://api.stackexchange.com/2.3/answers/{";".join(ans_ids)}'
                 f'?site=stackoverflow&filter=withbody')
        req = urllib.request.Request(a_url, headers={'User-Agent': 'TFactoryEval/1.0'})
        with urllib.request.urlopen(req, timeout=20) as r:
            raw_a = gzip.decompress(r.read()) if r.info().get('Content-Encoding') == 'gzip' else r.read()
        ans_map = {a['answer_id']: a for a in json.loads(raw_a).get('items', [])}
        for q in qs:
            aid = q.get('accepted_answer_id')
            if aid not in ans_map:
                continue
            title = html.unescape(q['title'])
            q_body = clean_html(q.get('body', ''))[:500]
            a_body = clean_html(ans_map[aid].get('body', ''))[:600]
            # Extract inline code / backtick identifiers as objective grading anchors
            anchors = list(dict.fromkeys(
                tok for tok in re.findall(r'`([A-Za-z_][A-Za-z0-9_.*()]{1,30})`', a_body)
                if len(tok) >= 3
            ))[:6]
            if not anchors:
                continue
            items.append({
                'id': f'so_{tag}_{q["question_id"]}',
                'tag': tag,
                'score': q['score'],
                'title': title,
                'question': f'{title}\n\n{q_body}',
                'accepted_excerpt': a_body,
                'anchors': anchors,
            })
    return items


def fetch_bfcl():
    def load_jsonl(repo_file):
        p = hf_hub_download('gorilla-llm/Berkeley-Function-Calling-Leaderboard', repo_file, repo_type='dataset')
        return [json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()]

    simple_q = load_jsonl('BFCL_v3_simple.json')
    simple_a = {r['id']: r['ground_truth'] for r in load_jsonl('possible_answer/BFCL_v3_simple.json')}
    mult_q = load_jsonl('BFCL_v3_multiple.json')
    mult_a = {r['id']: r['ground_truth'] for r in load_jsonl('possible_answer/BFCL_v3_multiple.json')}
    irrel_q = load_jsonl('BFCL_v3_irrelevance.json')

    cases = []
    for row in simple_q[:12]:
        cases.append({
            'id': row['id'],
            'kind': 'simple',
            'prompt': row['question'][0][0]['content'],
            'tools': row['function'],
            'ground_truth': simple_a[row['id']],
        })
    for row in mult_q[:8]:
        cases.append({
            'id': row['id'],
            'kind': 'multiple',
            'prompt': row['question'][0][0]['content'],
            'tools': row['function'],
            'ground_truth': mult_a[row['id']],
        })
    for row in irrel_q[:8]:
        cases.append({
            'id': row['id'],
            'kind': 'irrelevance',
            'prompt': row['question'][0][0]['content'],
            'tools': row['function'],
            'ground_truth': [],
        })
    return cases


def fetch_humaneval():
    url = 'https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz'
    req = urllib.request.Request(url, headers={'User-Agent': 'TFactoryEval/1.0'})
    with urllib.request.urlopen(req, timeout=20) as r:
        lines = gzip.decompress(r.read()).decode().splitlines()
    rows = [json.loads(l) for l in lines]
    # Pick concise, high-signal tasks across string, list, math, recursion
    picked = [r for r in rows if len(r['prompt']) < 700][:20]
    return [{
        'task_id': r['task_id'],
        'prompt': r['prompt'],
        'entry_point': r['entry_point'],
        'test': r['test'],
    } for r in picked]


def build_screening_prompts(so_items, bfcl_cases, he_items):
    """Build 32 high-signal prompts for the 20,000-config logit/KL/cosine screen."""
    prompts = []
    # 8 Stack Overflow coding prompts (2 per tag)
    seen_tags = {}
    for item in so_items:
        t = item['tag']
        if seen_tags.get(t, 0) < 2:
            seen_tags[t] = seen_tags.get(t, 0) + 1
            # Prefix with a real snippet/start from accepted answer
            prefix = item['accepted_excerpt'].split('\n')[0][:80]
            prompts.append(('so', item['title'][:200], prefix))

    # 8 Coding prompts (HumanEval + Python/JS/SQL/TS)
    for r in he_items[:4]:
        # Keep signature + concise docstring summary in screen_prompts (full prompt in Stage 2)
        compact = '\n'.join(r['prompt'].splitlines()[:8])[:260]
        prompts.append(('code', f"Complete this Python function:\n{compact}", f"```python\n{compact}\n"))
    prompts.extend([
        ('code', 'Write only one Python function: unique(xs) returns duplicate-free list in order.', '```python\ndef unique(xs):\n'),
        ('code', 'Write only one Python function: rotate(xs, k) rotates right by k.', '```python\ndef rotate(xs, k):\n'),
        ('code', 'Only output JavaScript function clamp(x, lo, hi).', '```javascript\nfunction clamp(x, lo, hi) {\n'),
        ('code', 'SQL query to list every row of users ordered by id.', '```sql\nSELECT * FROM'),
    ])

    # 8 Tool-calling prompts (BFCL formatted in Qwen3.5 tool_call XML)
    for case in bfcl_cases[:8]:
        compact_tools = [{'name': t['name'], 'description': t['description'][:90],
                          'parameters': {'required': t.get('parameters', {}).get('required', [])}}
                         for t in case['tools'][:2]]
        tools_json = json.dumps(compact_tools)
        sys_msg = (
            "Tools:\n<tools>\n"
            f"{tools_json}\n</tools>\n"
            "Respond with <tool_call> JSON if a tool applies."
        )
        prefix = '<tool_call>\n{"name": "' if case['kind'] != 'irrelevance' else 'I cannot'
        prompts.append(('tool', sys_msg + '\nUser: ' + case['prompt'][:160], prefix))

    # 8 QA / Math / JSON / Logic prompts (including 4 heldout)
    prompts.extend([
        ('qa', 'What is 17 times 13? Reply with the number only.', ''),
        ('qa', 'Name the capital of Japan. One word only.', ''),
        ('qa', 'Reverse the letters in planet. One word only.', ''),
        ('qa', 'Return only JSON with key answer and integer seven.', '{"answer": '),
        ('holdout', 'What is 6 times 7? Reply with the number only.', ''),
        ('holdout', 'What is the capital of France? One word.', ''),
        ('holdout', 'Python: how do you create an empty set without making a dict?', 'set('),
        ('holdout', 'Write a JSON tool call for lookup_order with id AB123.', '{"name": "lookup_order", "arguments": {"id": "'),
    ])

    records = []
    for cat, q, a in prompts:
        text = f'<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{a}'
        ids = TOK.encode(text, add_special_tokens=False).ids
        records.append({'cat': cat, 'ids': ids})
    return records


def main():
    so = fetch_stackoverflow()
    bfcl = fetch_bfcl()
    he = fetch_humaneval()
    screen_prompts = build_screening_prompts(so, bfcl, he)
    suite = {
        'stackoverflow': so,
        'bfcl': bfcl,
        'humaneval': he,
        'screen_prompts': screen_prompts,
    }
    out_file = OUT / 'eval_suite.json'
    out_file.write_text(json.dumps(suite))
    print(f'Saved {out_file}: SO={len(so)}, BFCL={len(bfcl)}, HumanEval={len(he)}, ScreenPrompts={len(screen_prompts)}')


if __name__ == '__main__':
    main()
