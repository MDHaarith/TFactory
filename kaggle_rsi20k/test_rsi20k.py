"""Local unit tests for 20K RSI sweep, incremental decode equivalence, and graders."""
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep_20k as s


def test_incremental_decode_matches_full_layers():
    torch.manual_seed(7)
    d_model = 1024
    # Build tiny synthetic weights matching Qwen3.5-0.8B tensor shapes for 24 layers
    # Wait: test directly on real GGUF weights if available for exact parity!
    model = Path.home() / 'models/Qwen3.5-0.8B-Q8_0.gguf'
    if not model.exists():
        return
    import json
    manifest = json.loads((Path(__file__).resolve().parents[1] / 'kaggle_pruning/manifest.json').read_text())
    s.META = {'sha': manifest['sha'], 'tensors': manifest['tensors']}
    weights = s.load_weights(model, 'cpu')
    prompt = [10, 20, 30, 40, 50]
    levels = [25] * 12 + [50] * 12

    # Full sequence forward through layers() on [10,20,30,40,50,60]
    seq = prompt + [60]
    ids_full = torch.tensor([seq], dtype=torch.long)
    emb_full = weights['token_embd.weight'][ids_full].float()
    lvl_t = torch.tensor([levels], dtype=torch.float32)
    valid = torch.ones_like(ids_full, dtype=torch.bool)
    h_full, _ = s.layers(emb_full, weights, 0, 24, lvl_t, valid)
    logits_full = s.scores(h_full, weights, torch.tensor([len(seq)]))

    # Incremental prefill on [10,20,30,40,50] then step_decode(60)
    logits0, states, pos = s.run_prefill_with_state(torch.tensor([prompt], dtype=torch.long), weights, levels)
    logits_inc = s.step_decode(60, pos, weights, states, levels)

    max_diff = (logits_full - logits_inc).abs().max().item()
    top_full = int(logits_full[0].argmax())
    top_inc = int(logits_inc[0].argmax())
    print(f'Incremental decode check: max_diff={max_diff:.6f} top_full={top_full} top_inc={top_inc}')
    assert max_diff < 1e-3 and top_full == top_inc


def test_graders():
    assert s.grade_python_code('```python\ndef add(a, b):\n    return a + b\n```',
                               'def check(fn): assert fn(2, 3) == 5', 'add')
    assert not s.grade_python_code('```python\ndef add(a, b):\n    return a - b\n```',
                                   'def check(fn): assert fn(2, 3) == 5', 'add')
    case = {'kind': 'simple', 'ground_truth': [{'calc': {'x': [10]}}]}
    assert s.grade_bfcl('<tool_call>{"name": "calc", "arguments": {"x": 10}}</tool_call>', case)
    assert not s.grade_bfcl('<tool_call>{"name": "calc", "arguments": {"x": 9}}</tool_call>', case)
    assert s.grade_bfcl('No tool needed.', {'kind': 'irrelevance'})
    assert not s.grade_bfcl('<tool_call>{"name": "calc", "arguments": {}}</tool_call>', {'kind': 'irrelevance'})
    assert s.grade_so('Use `yield` inside a generator function.', {'anchors': ['yield', 'generator']})
    g = s.grid_100()
    assert len(g) == 100 and g[0] == 0 and g[-1] == 500
    mock_records = [
        {'policy': 'early_late', 'p0': 10, 'p1': 20, 'blocks_pruned_fraction': 0.05,
         'mean_kl': 0.01, 'worst_kl': 0.02, 'min_cosine': 0.992, 'top1_matches': 28},
        {'policy': 'gdn_attn', 'p0': 50, 'p1': 10, 'blocks_pruned_fraction': 0.12,
         'mean_kl': 0.02, 'worst_kl': 0.05, 'min_cosine': 0.988, 'top1_matches': 26},
    ]
    cands = s.pick_stage2_candidates(mock_records)
    assert len(cands) >= 4
    print('Grader, grid_100, and candidate-picker tests passed')


if __name__ == '__main__':
    test_graders()
    test_incremental_decode_matches_full_layers()
