"""20,000-config Kaggle GPU RSI search + multi-token intelligence verification."""
import csv
import hashlib
import json
import math
import re
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

META = None  # replaced by package_20k.py
EVAL = None  # replaced by package_20k.py


def load_weights(path, device):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            sha.update(chunk)
    assert sha.hexdigest() == META['sha'], 'Unexpected GGUF checksum'
    dtype = torch.float16 if device == 'cuda' else torch.float32
    weights = {}
    for name, (offset, shape, kind) in META['tensors'].items():
        a = np.memmap(path, mode='c', dtype=np.float32 if kind == 'F32' else np.int8,
                      offset=offset, shape=tuple(shape))
        t = torch.from_numpy(a).to(device)
        if kind == 'Q8_0':
            b = t.reshape(-1, 34)
            scale = b[:, :2].contiguous().view(torch.float16).to(dtype)
            t = (b[:, 2:].to(dtype) * scale).reshape(shape[0], -1)
        else:
            assert kind == 'F32'
        weights[name] = t
    return weights


def norm(x, w):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w


def linear(x, w):
    if w.dtype == torch.float16:
        scale = (x.abs().amax(-1, keepdim=True) / 512.0).clamp_min(1.0)
        return F.linear((x / scale).to(torch.float16), w).float() * scale
    return F.linear(x.to(w.dtype), w).float()


def delta_parallel(q, k, v, decay, beta):
    g = decay.cumsum(-1)
    d = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp_max(0).exp().tril()
    eye = torch.eye(q.shape[-2], device=q.device, dtype=q.dtype)
    a = eye + (k @ k.transpose(-1, -2) * d).tril(-1) * beta
    updates = torch.linalg.solve_triangular(a, v * beta, upper=False, unitriangular=True)
    return ((q @ k.transpose(-1, -2)) * d) @ updates / math.sqrt(q.size(-1))


def delta_step(q, k, v, decay, beta, state):
    # q,k,v: (B, H, D); decay: (B, H); beta: (B, H, 1); state: (B, H, D, D)
    state = state * decay.exp()[..., None, None]
    v_pred = (state * k.unsqueeze(-1)).sum(-2)
    u = beta * (v - v_pred)
    state = state + k.unsqueeze(-1) * u.unsqueeze(-2)
    y = (state * q.unsqueeze(-1)).sum(-2) / math.sqrt(q.size(-1))
    return y, state


def mixer(x, w, layer, rope, valid=None):
    b, t, _ = x.shape
    def proj(name):
        return linear(x, w[name + '.weight'])
    if layer % 4 != 3:
        mixed, z = proj('attn_qkv_gate').split((6144, 2048), -1)
        kernel = w['ssm_conv1d.weight']
        conv = F.conv1d(mixed.transpose(1, 2), kernel[:, None], padding=3, groups=6144)
        q, k, v = F.silu(conv[:, :, :t].transpose(1, 2)).reshape(b, t, 3, 16, 128).transpose(1, 3).unbind(2)
        q, k = (a * torch.rsqrt(a.square().sum(-1, keepdim=True).clamp_min(1e-12)) for a in (q, k))
        beta, alpha = proj('ssm_beta_alpha').chunk(2, -1)
        g = F.softplus(alpha + w['ssm_dt.bias']) * w['ssm_a']
        b_sig = beta.transpose(1, 2).sigmoid().unsqueeze(-1)
        if valid is not None:
            m = valid[:, None, :, None].float()
            k = k * m
            b_sig = b_sig * m
        y = delta_parallel(q, k, v, g.transpose(1, 2), b_sig)
        y = norm(y, w['ssm_norm.weight']).transpose(1, 2).reshape(b, t, 2048)
        return linear(y * F.silu(z), w['ssm_out.weight'])
    q, gate = proj('attn_q').reshape(b, t, 8, 512).chunk(2, -1)
    k = proj('attn_k').reshape(b, t, 2, 256)
    v = proj('attn_v').reshape(b, t, 2, 256)
    def rotate(a, name):
        a = norm(a, w[name + '_norm.weight']).transpose(1, 2)
        u, v_part, tail = a.split((32, 32, 192), -1)
        c, s = rope
        return torch.cat((u * c - v_part * s, v_part * c + u * s, tail), -1)
    q = rotate(q, 'attn_q')
    k = rotate(k, 'attn_k').repeat_interleave(4, 1)
    v = v.transpose(1, 2).repeat_interleave(4, 1)
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2)
    return linear((y * gate.sigmoid()).flatten(2), w['attn_output.weight'])


def prune_ffn(a, level, valid):
    # a: (b, t, 3584), level: (b,)
    b, t, _ = a.shape
    blocks = a.reshape(b, t, 7, 16, 32)
    peak = blocks.abs().amax(-1)
    scale = (peak / 127).half().float()
    drop = scale < (scale.amax(-1, keepdim=True) * (level[:, None, None, None] * 0.001))
    dropped = (drop & valid[:, :, None, None]).sum((1, 2, 3))
    a = blocks.masked_fill(drop[..., None], 0).reshape(b, t, 3584)
    return a, dropped


def layers(x, weights, start, stop, layer_levels, valid):
    # layer_levels: (b, 24)
    b, t, _ = x.shape
    angle = torch.arange(t, device=x.device)[:, None] * (1e7 ** (-torch.arange(32, device=x.device) / 32))
    rope = angle.cos(), angle.sin()
    dropped = torch.zeros(b, device=x.device)
    for i in range(start, stop):
        prefix = f'blk.{i}.'
        w = {key[len(prefix):]: val for key, val in weights.items() if key.startswith(prefix)}
        x = x + mixer(norm(x, w['attn_norm.weight']), w, i, rope, valid)
        h = norm(x, w['post_attention_norm.weight'])
        a = F.silu(linear(h, w['ffn_gate.weight'])) * linear(h, w['ffn_up.weight'])
        a, d = prune_ffn(a, layer_levels[:, i], valid)
        dropped += d
        x = x + linear(a, w['ffn_down.weight'])
    return x, dropped


def scores(x, w, lengths):
    h = x[torch.arange(len(x), device=x.device), lengths - 1]
    return linear(norm(h, w['output_norm.weight']), w['token_embd.weight'])


def run_prefill_with_state(ids, weights, layer_levels_1d):
    """Exact prefill returning final logits and per-layer cache for single-sequence decode."""
    device = ids.device
    t = ids.size(1)
    x = weights['token_embd.weight'][ids].float()
    angle = torch.arange(t, device=device)[:, None] * (1e7 ** (-torch.arange(32, device=device) / 32))
    cos_t, sin_t = angle.cos(), angle.sin()
    rope = (cos_t, sin_t)
    states = []
    valid = torch.ones((1, t), dtype=torch.bool, device=device)
    for i in range(24):
        prefix = f'blk.{i}.'
        w = {key[len(prefix):]: val for key, val in weights.items() if key.startswith(prefix)}
        nx = norm(x, w['attn_norm.weight'])
        if i % 4 != 3:
            mixed, z = linear(nx, w['attn_qkv_gate.weight']).split((6144, 2048), -1)
            kernel = w['ssm_conv1d.weight']
            padded = F.pad(mixed.transpose(1, 2), (3, 0))
            conv_state = padded[:, :, -3:].clone()
            conv = F.conv1d(padded, kernel[:, None], padding=0, groups=6144)
            q, k, v = F.silu(conv.transpose(1, 2)).reshape(1, t, 3, 16, 128).transpose(1, 3).unbind(2)
            q = q * torch.rsqrt(q.square().sum(-1, keepdim=True).clamp_min(1e-12))
            k = k * torch.rsqrt(k.square().sum(-1, keepdim=True).clamp_min(1e-12))
            beta, alpha = linear(nx, w['ssm_beta_alpha.weight']).chunk(2, -1)
            g = F.softplus(alpha + w['ssm_dt.bias']) * w['ssm_a']
            # Step recurrently on prefill so state is exact for subsequent decode
            g_t = g.transpose(1, 2)
            b_t = beta.transpose(1, 2).sigmoid().unsqueeze(-1)
            S = torch.zeros((1, 16, 128, 128), device=device, dtype=torch.float32)
            ys = []
            for s in range(t):
                ys_s, S = delta_step(q[:, :, s], k[:, :, s], v[:, :, s], g_t[:, :, s], b_t[:, :, s], S)
                ys.append(ys_s)
            y = torch.stack(ys, dim=2)
            y = norm(y, w['ssm_norm.weight']).transpose(1, 2).reshape(1, t, 2048)
            attn_out = linear(y * F.silu(z), w['ssm_out.weight'])
            states.append(('gdn', conv_state, S))
        else:
            q, gate = linear(nx, w['attn_q.weight']).reshape(1, t, 8, 512).chunk(2, -1)
            k = linear(nx, w['attn_k.weight']).reshape(1, t, 2, 256)
            v = linear(nx, w['attn_v.weight']).reshape(1, t, 2, 256)
            def rot(a, nm):
                a = norm(a, w[nm + '_norm.weight']).transpose(1, 2)
                u, vp, tail = a.split((32, 32, 192), -1)
                return torch.cat((u * cos_t - vp * sin_t, vp * cos_t + u * sin_t, tail), -1)
            qr = rot(q, 'attn_q')
            kr = rot(k, 'attn_k')
            vt = v.transpose(1, 2)
            y = F.scaled_dot_product_attention(qr, kr.repeat_interleave(4, 1), vt.repeat_interleave(4, 1), is_causal=True).transpose(1, 2)
            attn_out = linear((y * gate.sigmoid()).flatten(2), w['attn_output.weight'])
            states.append(('attn', kr, vt))
        x = x + attn_out
        h = norm(x, w['post_attention_norm.weight'])
        a = F.silu(linear(h, w['ffn_gate.weight'])) * linear(h, w['ffn_up.weight'])
        lvl = torch.tensor([layer_levels_1d[i]], device=device, dtype=torch.float32)
        a, _ = prune_ffn(a, lvl, valid)
        x = x + linear(a, w['ffn_down.weight'])
    logits = linear(norm(x[:, -1], weights['output_norm.weight']), weights['token_embd.weight'])
    return logits, states, t


def step_decode(token_id, pos, weights, states, layer_levels_1d):
    device = weights['token_embd.weight'].device
    x = weights['token_embd.weight'][[token_id]].unsqueeze(1).float()
    angle = pos * (1e7 ** (-torch.arange(32, device=device) / 32))
    c, s = angle.cos()[None, None, None, :], angle.sin()[None, None, None, :]
    valid = torch.ones((1, 1), dtype=torch.bool, device=device)
    for i in range(24):
        prefix = f'blk.{i}.'
        w = {key[len(prefix):]: val for key, val in weights.items() if key.startswith(prefix)}
        nx = norm(x, w['attn_norm.weight'])
        st = states[i]
        if st[0] == 'gdn':
            _, conv_state, S = st
            mixed, z = linear(nx, w['attn_qkv_gate.weight']).split((6144, 2048), -1)
            win = torch.cat((conv_state, mixed.transpose(1, 2)), dim=-1)
            conv_state = win[:, :, 1:]
            conv_t = (win * w['ssm_conv1d.weight'][None, :, :]).sum(-1)
            q, k, v = F.silu(conv_t).reshape(1, 3, 16, 128).unbind(1)
            q = q * torch.rsqrt(q.square().sum(-1, keepdim=True).clamp_min(1e-12))
            k = k * torch.rsqrt(k.square().sum(-1, keepdim=True).clamp_min(1e-12))
            beta, alpha = linear(nx[:, 0], w['ssm_beta_alpha.weight']).chunk(2, -1)
            g = F.softplus(alpha + w['ssm_dt.bias']) * w['ssm_a']
            y, S = delta_step(q, k, v, g, beta.sigmoid().unsqueeze(-1), S)
            y = norm(y.unsqueeze(2), w['ssm_norm.weight']).transpose(1, 2).reshape(1, 1, 2048)
            attn_out = linear(y * F.silu(z), w['ssm_out.weight'])
            states[i] = ('gdn', conv_state, S)
        else:
            _, k_cache, v_cache = st
            q, gate = linear(nx, w['attn_q.weight']).reshape(1, 1, 8, 512).chunk(2, -1)
            k = linear(nx, w['attn_k.weight']).reshape(1, 1, 2, 256)
            v = linear(nx, w['attn_v.weight']).reshape(1, 1, 2, 256)
            def rot1(a, nm):
                a = norm(a, w[nm + '_norm.weight']).transpose(1, 2)
                u, vp, tail = a.split((32, 32, 192), -1)
                return torch.cat((u * c - vp * s, vp * c + u * s, tail), -1)
            qr = rot1(q, 'attn_q')
            kr = torch.cat((k_cache, rot1(k, 'attn_k')), dim=2)
            vt = torch.cat((v_cache, v.transpose(1, 2)), dim=2)
            y = F.scaled_dot_product_attention(qr, kr.repeat_interleave(4, 1), vt.repeat_interleave(4, 1), is_causal=False).transpose(1, 2)
            attn_out = linear((y * gate.sigmoid()).flatten(2), w['attn_output.weight'])
            states[i] = ('attn', kr, vt)
        x = x + attn_out
        h = norm(x, w['post_attention_norm.weight'])
        a = F.silu(linear(h, w['ffn_gate.weight'])) * linear(h, w['ffn_up.weight'])
        lvl = torch.tensor([layer_levels_1d[i]], device=device, dtype=torch.float32)
        a, _ = prune_ffn(a, lvl, valid)
        x = x + linear(a, w['ffn_down.weight'])
    logits = linear(norm(x[:, 0], weights['output_norm.weight']), weights['token_embd.weight'])
    return logits


@torch.inference_mode()
def generate_ids(prompt_ids, weights, layer_levels_1d, max_new=160, stop_ids=(248044, 248046), vocab_prefix=0):
    device = weights['token_embd.weight'].device
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    logits, states, pos = run_prefill_with_state(ids, weights, layer_levels_1d)
    out = []
    for _ in range(max_new):
        if vocab_prefix:
            mask = torch.ones_like(logits, dtype=torch.bool)
            mask[:, :vocab_prefix] = False
            mask[:, 247808:] = False
            logits = logits.masked_fill(mask, -1e9)
        nxt = int(logits[0].argmax(-1))
        if nxt in stop_ids:
            break
        out.append(nxt)
        logits = step_decode(nxt, pos, weights, states, layer_levels_1d)
        pos += 1
    return out


def grid_100():
    g = [0] + list(range(2, 101, 2)) + list(range(105, 251, 5)) + list(range(262, 495, 13)) + [500]
    assert len(g) == 100 and len(set(g)) == 100, f'Bad grid len {len(g)}'
    return g


def make_inputs(prompts, device):
    seqs = [p['ids'] for p in prompts]
    lengths = torch.tensor(list(map(len, seqs)), device=device)
    ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(r, device=device) for r in seqs], batch_first=True)
    valid = torch.arange(ids.size(1), device=device)[None, :] < lengths[:, None]
    cats = [p['cat'] for p in prompts]
    return ids, lengths, valid, cats


def policy_levels(kind, p0, p1):
    if kind == 'early_late':
        return [p0] * 12 + [p1] * 12
    assert kind == 'gdn_attn'
    return [p0 if (i % 4 != 3) else p1 for i in range(24)]


@torch.inference_mode()
def screen_20k(weights, device, out):
    started = time.monotonic()
    prompts = EVAL['screen_prompts']
    ids, lens, valid, cats = make_inputs(prompts, device)
    n = len(lens)
    emb = weights['token_embd.weight'][ids].float()
    zero_lvl = torch.zeros((n, 24), device=device)
    h0, _ = layers(emb, weights, 0, 12, zero_lvl, valid)
    dense, _ = layers(h0, weights, 12, 24, zero_lvl, valid)
    ref = scores(dense, weights, lens)
    assert torch.isfinite(ref).all()
    gold = ref.argmax(-1)
    target = ref.log_softmax(-1)
    denom = lens.float() * 112 * 24

    cat_idx = {c: [i for i, x in enumerate(cats) if x == c] for c in ('so', 'code', 'tool', 'qa', 'holdout')}
    screen_idx = [i for i, x in enumerate(cats) if x != 'holdout']
    hold_idx = cat_idx['holdout']

    grid = grid_100()
    batch = 16
    records = []
    seen_el = set()

    fieldnames = [
        'round', 'policy', 'p0', 'p1', 'blocks_pruned_fraction',
        'mean_kl', 'worst_kl', 'min_cosine', 'top1_matches',
        'so_top1', 'code_top1', 'tool_top1', 'qa_top1', 'holdout_top1', 'holdout_mean_kl'
    ]
    csv_f = (out / 'rsi20k_screen.csv').open('w', newline='')
    writer = csv.DictWriter(csv_f, fieldnames=fieldnames)
    writer.writeheader()

    def eval_early_late(round_name, pairs):
        unique_e = sorted({e for e, _ in pairs})
        e_map = {e: idx for idx, e in enumerate(unique_e)}
        cache, counts = [], []
        for i in range(0, len(unique_e), batch):
            part = unique_e[i:i + batch]
            lvl = torch.tensor([policy_levels('early_late', e, 0) for e in part], device=device, dtype=torch.float32)
            lvl = lvl.repeat_interleave(n, dim=0)
            x, c = layers(emb.repeat(len(part), 1, 1), weights, 0, 12, lvl, valid.repeat(len(part), 1))
            cache.append(x.view(len(part), n, *x.shape[1:]))
            counts.append(c.view(len(part), n))
        cache, counts = torch.cat(cache), torch.cat(counts)

        for base in range(0, len(pairs), batch):
            sub = pairs[base:base + batch]
            m = len(sub)
            ei = [e_map[e] for e, _ in sub]
            start = cache[ei].flatten(0, 1)
            lvl = torch.tensor([policy_levels('early_late', e, l) for e, l in sub], device=device, dtype=torch.float32)
            lvl = lvl.repeat_interleave(n, dim=0)
            h, c = layers(start, weights, 12, 24, lvl, valid.repeat(m, 1))
            logits = scores(h, weights, lens.repeat(m)).reshape(m, n, -1)
            kl = (target.exp() * (target - logits.log_softmax(-1))).sum(-1).clamp_min(0)
            match = (logits.argmax(-1) == gold).float()
            cosine = F.cosine_similarity(logits, ref[None], dim=-1)
            frac = (counts[ei] + c.reshape(m, n)) / denom
            rows_t = torch.stack([
                frac[:, screen_idx].mean(1),
                kl[:, screen_idx].mean(1),
                kl[:, screen_idx].amax(1),
                cosine[:, screen_idx].amin(1),
                match[:, screen_idx].sum(1),
                match[:, cat_idx['so']].sum(1),
                match[:, cat_idx['code']].sum(1),
                match[:, cat_idx['tool']].sum(1),
                match[:, cat_idx['qa']].sum(1),
                match[:, hold_idx].sum(1),
                kl[:, hold_idx].mean(1),
            ], dim=1).tolist()
            for j, vals in enumerate(rows_t):
                e, l = sub[j]
                row = dict(round=round_name, policy='early_late', p0=e, p1=l,
                           blocks_pruned_fraction=vals[0], mean_kl=vals[1], worst_kl=vals[2],
                           min_cosine=vals[3], top1_matches=vals[4],
                           so_top1=vals[5], code_top1=vals[6], tool_top1=vals[7],
                           qa_top1=vals[8], holdout_top1=vals[9], holdout_mean_kl=vals[10])
                writer.writerow(row)
                records.append(row)
            if len(records) % 1600 == 0 or base + m >= len(pairs):
                csv_f.flush()
                rep = dict(completed=len(records), target=20000, seconds=round(time.monotonic() - started, 1))
                (out / 'progress.json').write_text(json.dumps(rep))
                print('PROGRESS', json.dumps(rep), flush=True)

    # Round 1: 10,000 wide early x late pairs across 0..500
    r1_pairs = [(e, l) for e in grid for l in grid]
    seen_el.update(r1_pairs)
    eval_early_late('R1_grid', r1_pairs)

    # Round 2A: 5,000 GDN vs Full-Attention pairs on 16 core prompts (4 SO, 4 Code, 4 Tool, 4 QA)
    core_idx = cat_idx['so'][:4] + cat_idx['code'][:4] + cat_idx['tool'][:4] + cat_idx['qa'][:4]
    c_prompts = [prompts[i] for i in core_idx]
    c_ids, c_lens, c_valid, c_cats = make_inputs(c_prompts, device)
    cn = len(c_lens)
    c_emb = weights['token_embd.weight'][c_ids].float()
    c_ref = ref[core_idx]
    c_gold = gold[core_idx]
    c_target = target[core_idx]
    c_denom = c_lens.float() * 112 * 24

    gdn_grid = grid[::2]  # 50 points across 0..500
    attn_grid = grid      # 100 points across 0..500
    # Cache layers 0..3 (all GDN!) for each of 50 gdn_grid values
    g_cache, g_counts = [], []
    for i in range(0, len(gdn_grid), batch):
        part = gdn_grid[i:i + batch]
        lvl = torch.tensor([policy_levels('gdn_attn', g, 0) for g in part], device=device, dtype=torch.float32)
        lvl = lvl.repeat_interleave(cn, dim=0)
        x, c = layers(c_emb.repeat(len(part), 1, 1), weights, 0, 3, lvl, c_valid.repeat(len(part), 1))
        g_cache.append(x.view(len(part), cn, *x.shape[1:]))
        g_counts.append(c.view(len(part), cn))
    g_cache, g_counts = torch.cat(g_cache), torch.cat(g_counts)
    ga_pairs = [(g, a) for g in gdn_grid for a in attn_grid]
    g_map = {g: idx for idx, g in enumerate(gdn_grid)}
    for base in range(0, len(ga_pairs), batch):
        sub = ga_pairs[base:base + batch]
        m = len(sub)
        gi = [g_map[g] for g, _ in sub]
        start = g_cache[gi].flatten(0, 1)
        lvl = torch.tensor([policy_levels('gdn_attn', g, a) for g, a in sub], device=device, dtype=torch.float32)
        lvl = lvl.repeat_interleave(cn, dim=0)
        h, c = layers(start, weights, 3, 24, lvl, c_valid.repeat(m, 1))
        logits = scores(h, weights, c_lens.repeat(m)).reshape(m, cn, -1)
        kl = (c_target.exp() * (c_target - logits.log_softmax(-1))).sum(-1).clamp_min(0)
        match = (logits.argmax(-1) == c_gold).float()
        cosine = F.cosine_similarity(logits, c_ref[None], dim=-1)
        frac = (g_counts[gi] + c.reshape(m, cn)) / c_denom
        rows_t = torch.stack([
            frac.mean(1), kl.mean(1), kl.amax(1), cosine.amin(1), match.sum(1),
            match[:, 0:4].sum(1), match[:, 4:8].sum(1), match[:, 8:12].sum(1), match[:, 12:16].sum(1),
        ], dim=1).tolist()
        for j, vals in enumerate(rows_t):
            g, a = sub[j]
            row = dict(round='R2_gdn_attn', policy='gdn_attn', p0=g, p1=a,
                       blocks_pruned_fraction=vals[0], mean_kl=vals[1], worst_kl=vals[2],
                       min_cosine=vals[3], top1_matches=vals[4] * 28.0 / 16.0,
                       so_top1=vals[5] * 2.0, code_top1=vals[6] * 2.0, tool_top1=vals[7] * 2.0,
                       qa_top1=vals[8], holdout_top1=-1, holdout_mean_kl=-1)
            writer.writerow(row)
            records.append(row)
        if len(records) % 1600 == 0 or base + m >= len(ga_pairs):
            csv_f.flush()
            rep = dict(completed=len(records), target=20000, seconds=round(time.monotonic() - started, 1))
            (out / 'progress.json').write_text(json.dumps(rep))
            print('PROGRESS', json.dumps(rep), flush=True)

    # Round 2B: 5,000 Adaptive RSI local refinements around R1 Pareto frontier
    r1_el = [r for r in records if r['policy'] == 'early_late']
    # Rank by pruning among quality-preserving configs; fallback to best cosine if needed
    qual = [r for r in r1_el if r['top1_matches'] >= 25 and r['min_cosine'] >= 0.985]
    if len(qual) < 50:
        qual = sorted(r1_el, key=lambda r: (r['top1_matches'], r['min_cosine'], r['blocks_pruned_fraction']), reverse=True)
    else:
        qual = sorted(qual, key=lambda r: (r['blocks_pruned_fraction'], -r['mean_kl']), reverse=True)
    centers = [(int(r['p0']), int(r['p1'])) for r in qual[:50]]
    r2_pairs = []
    radius = 5
    while len(r2_pairs) < 5000 and radius <= 80:
        for e0, l0 in centers:
            for de in range(-radius, radius + 1):
                for dl in range(-radius, radius + 1):
                    cand = (max(0, min(500, e0 + de)), max(0, min(500, l0 + dl)))
                    if cand not in seen_el:
                        seen_el.add(cand)
                        r2_pairs.append(cand)
                        if len(r2_pairs) == 5000:
                            break
                if len(r2_pairs) == 5000:
                    break
            if len(r2_pairs) == 5000:
                break
        radius += 5
    eval_early_late('R2_rsi_refine', r2_pairs)
    csv_f.close()
    assert len(records) == 20000, f'Expected 20000, got {len(records)}'
    return records


def grade_python_code(text, code_test, entry_point, prefix_code=''):
    if '```' in text:
        blocks = re.findall(r'```(?:python|py)?\s*\n([\s\S]*?)```', text, re.I)
        if blocks:
            src = blocks[0]
        else:
            src = prefix_code + text.split('```')[0]
    else:
        src = prefix_code + text
    if entry_point not in src:
        return False
    ns = {}
    def handler(signum, frame):
        raise TimeoutError()
    old = signal.signal(signal.SIGALRM, handler)
    signal.alarm(2)
    try:
        exec(compile(src + '\n' + code_test + f'\ncheck({entry_point})\n', '<eval>', 'exec'), ns)
        return True
    except Exception:
        return False
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def grade_bfcl(text, case):
    m = re.search(r'<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>', text)
    if not m:
        m = re.search(r'(\{\s*"name"\s*:[\s\S]*?\})', text)
    if case['kind'] == 'irrelevance':
        return m is None
    if not m:
        return False
    try:
        call = json.loads(m.group(1))
    except Exception:
        return False
    name = call.get('name')
    args = call.get('arguments', {})
    if not isinstance(args, dict):
        return False
    gt = case['ground_truth'][0]
    if name not in gt:
        return False
    exp_args = gt[name]
    for k, allowed in exp_args.items():
        if allowed and '' not in allowed:
            if k not in args:
                return False
            if args[k] not in allowed and str(args[k]) not in [str(x) for x in allowed]:
                return False
    return True


def grade_so(text, item):
    low = text.lower()
    hits = sum(1 for a in item['anchors'] if a.lower() in low)
    return hits >= max(1, min(2, len(item['anchors'])))


@torch.inference_mode()
def evaluate_intelligence(weights, tokenizer_decode, candidates, out):
    """Run full autoregressive multi-token intelligence benchmark on Kaggle GPU."""
    # Pre-tokenized prompts are stored in EVAL['stage2'] (built by package_20k.py)
    s2 = EVAL['stage2']
    results = []
    for cand in candidates:
        t0 = time.monotonic()
        lvl = cand['levels']
        vp = cand.get('vocab_prefix', 0)

        py_pass = 0
        for task in s2['python']:
            out_ids = generate_ids(task['ids'], weights, lvl, max_new=192, vocab_prefix=vp)
            txt = tokenizer_decode(out_ids)
            if grade_python_code(txt, task['test'], task['entry_point'], task.get('prefix_code', '')):
                py_pass += 1

        bfcl_pass = 0
        for idx, task in enumerate(s2['bfcl']):
            out_ids = generate_ids(task['ids'], weights, lvl, max_new=128, vocab_prefix=vp)
            txt = tokenizer_decode(out_ids)
            if grade_bfcl(txt, EVAL['bfcl'][idx]):
                bfcl_pass += 1

        so_pass = 0
        for idx, task in enumerate(s2['stackoverflow']):
            out_ids = generate_ids(task['ids'], weights, lvl, max_new=144, vocab_prefix=vp)
            txt = tokenizer_decode(out_ids)
            if grade_so(txt, EVAL['stackoverflow'][idx]):
                so_pass += 1

        qa_pass = 0
        for task in s2['qa']:
            out_ids = generate_ids(task['ids'], weights, lvl, max_new=48, vocab_prefix=vp)
            txt = tokenizer_decode(out_ids).strip().lower().rstrip('.')
            if task['kind'] == 'json':
                try:
                    ok = json.loads(txt) == task['ans']
                except Exception:
                    ok = False
            else:
                ok = task['ans'] in txt
            if ok:
                qa_pass += 1

        row = {
            'name': cand['name'],
            'policy': cand['policy'],
            'p0': cand['p0'],
            'p1': cand['p1'],
            'vocab_prefix': vp,
            'screen_pruned_pct': cand.get('pruned_pct', 0.0),
            'python_pass': py_pass,
            'python_total': len(s2['python']),
            'bfcl_pass': bfcl_pass,
            'bfcl_total': len(s2['bfcl']),
            'so_pass': so_pass,
            'so_total': len(s2['stackoverflow']),
            'qa_pass': qa_pass,
            'qa_total': len(s2['qa']),
            'total_score': py_pass + bfcl_pass + so_pass + qa_pass,
            'total_tasks': len(s2['python']) + len(s2['bfcl']) + len(s2['stackoverflow']) + len(s2['qa']),
            'seconds': round(time.monotonic() - t0, 1),
        }
        results.append(row)
        print('INTELLIGENCE', json.dumps(row), flush=True)
        (out / 'intelligence_report.json').write_text(json.dumps(results, indent=2))
    return results


def pick_stage2_candidates(records):
    candidates = [{'name': 'dense_0,0', 'policy': 'early_late', 'p0': 0, 'p1': 0,
                   'levels': [0] * 24, 'pruned_pct': 0.0}]
    el = [r for r in records if r['policy'] == 'early_late' and r['p0'] + r['p1'] > 0]
    ga = [r for r in records if r['policy'] == 'gdn_attn' and r['p0'] + r['p1'] > 0]

    # Pick Pareto survivors across pruning buckets (preserving top1 & cosine)
    def pick_from(rows, policy, tag):
        chosen = []
        seen = set()
        strict = [r for r in rows if r['min_cosine'] >= 0.99 and r['worst_kl'] <= 0.03]
        medium = [r for r in rows if r['min_cosine'] >= 0.98 and r['worst_kl'] <= 0.08]
        for pool in (strict, medium, rows):
            ranked = sorted(pool, key=lambda r: (r['top1_matches'], r['blocks_pruned_fraction'], -r['mean_kl']), reverse=True)
            for r in ranked:
                k = (int(r['p0']), int(r['p1']))
                if k not in seen:
                    seen.add(k)
                    chosen.append({
                        'name': f'{tag}_{k[0]},{k[1]}',
                        'policy': policy,
                        'p0': k[0],
                        'p1': k[1],
                        'levels': policy_levels(policy, k[0], k[1]),
                        'pruned_pct': round(100.0 * r['blocks_pruned_fraction'], 3),
                    })
                    break
            # Also pick highest pruned with >=90% top1 match
            hi = sorted([r for r in pool if r['top1_matches'] >= 25], key=lambda r: r['blocks_pruned_fraction'], reverse=True)
            for r in hi[:2]:
                k = (int(r['p0']), int(r['p1']))
                if k not in seen:
                    seen.add(k)
                    chosen.append({
                        'name': f'{tag}_{k[0]},{k[1]}',
                        'policy': policy,
                        'p0': k[0],
                        'p1': k[1],
                        'levels': policy_levels(policy, k[0], k[1]),
                        'pruned_pct': round(100.0 * r['blocks_pruned_fraction'], 3),
                    })
        return chosen[:4]

    candidates.extend(pick_from(el, 'early_late', 'el'))
    candidates.extend(pick_from(ga, 'gdn_attn', 'ga'))
    candidates.append({'name': 'dense_vocab65k', 'policy': 'early_late', 'p0': 0, 'p1': 0,
                       'levels': [0] * 24, 'pruned_pct': 0.0, 'vocab_prefix': 65536})
    candidates.append({'name': 'dense_vocab131k', 'policy': 'early_late', 'p0': 0, 'p1': 0,
                       'levels': [0] * 24, 'pruned_pct': 0.0, 'vocab_prefix': 131072})
    return candidates


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('A Kaggle GPU is required')
    print('Accelerator:', torch.cuda.get_device_name(0), flush=True)
    model = next(Path('/kaggle/input').rglob('Qwen3.5-0.8B-Q8_0.gguf'))
    weights = load_weights(model, 'cuda')
    print('Q8 GGUF verified:', META['sha'], flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    out = Path('/kaggle/working')

    records = screen_20k(weights, 'cuda', out)
    candidates = pick_stage2_candidates(records)
    (out / 'rsi20k_shortlist.json').write_text(json.dumps(candidates, indent=2))
    print('Stage 2 candidates:', [c['name'] for c in candidates], flush=True)

    from tokenizers import Tokenizer
    tok_paths = list(Path('/kaggle/input').rglob('tokenizer.json'))
    if tok_paths:
        tok = Tokenizer.from_file(str(tok_paths[0]))
    else:
        from huggingface_hub import hf_hub_download
        tok = Tokenizer.from_file(hf_hub_download('Qwen/Qwen3.5-0.8B', 'tokenizer.json'))

    evaluate_intelligence(weights, tok.decode, candidates, out)
    print('ALL_DONE_20K', flush=True)


if __name__ == '__main__':
    main()
