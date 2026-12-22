"""CUDA screening of layer-dependent FFN block masks on Qwen3.5-0.8B Q8_0."""
import csv
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

META = None  # replaced by prepare when packaging


def load(path, device):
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
            # Exact Q8_0 bytes and scales; matmuls use unpacked weights.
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
    return F.linear(x.to(w.dtype), w).float()


def delta(q, k, v, decay, beta):
    # Solve the causal Gated DeltaNet recurrence in parallel. With L strictly
    # lower triangular, (I-L)^-1 = (I+L)(I+L^2)(I+L^4)... for a finite prefix.
    g = decay.cumsum(-1)
    d = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp_max(0).exp().tril()
    lower = -(k @ k.transpose(-1, -2) * d).tril(-1) * beta
    updates = v * beta
    for _ in range((q.shape[-2] - 1).bit_length()):
        updates = updates + lower @ updates
        lower = lower @ lower
    return ((q @ k.transpose(-1, -2)) * d) @ updates / math.sqrt(q.size(-1))


def mixer(x, w, layer, rope):
    b, t, _ = x.shape
    def proj(name):
        return linear(x, w[name+'.weight'])
    if layer % 4 != 3:
        mixed, z = proj('attn_qkv_gate').split((6144, 2048), -1)
        kernel = w['ssm_conv1d.weight']
        conv = F.conv1d(mixed.transpose(1, 2), kernel[:, None], padding=3, groups=6144)
        q, k, v = F.silu(conv[:, :, :t].transpose(1, 2)).reshape(b,t,3,16,128).transpose(1,3).unbind(2)
        q, k = (a * torch.rsqrt(a.square().sum(-1, keepdim=True).clamp_min(1e-12)) for a in (q,k))
        beta, alpha = proj('ssm_beta_alpha').chunk(2, -1)
        g = F.softplus(alpha + w['ssm_dt.bias']) * w['ssm_a']
        y = delta(q,k,v,g.transpose(1,2),beta.transpose(1,2).sigmoid().unsqueeze(-1))
        y = norm(y, w['ssm_norm.weight']).transpose(1,2).reshape(b,t,2048)
        return linear(y * F.silu(z), w['ssm_out.weight'])
    q, gate = proj('attn_q').reshape(b,t,8,512).chunk(2,-1)
    k = proj('attn_k').reshape(b,t,2,256)
    v = proj('attn_v').reshape(b,t,2,256)
    def rotate(a, name):
        a = norm(a, w[name+'_norm.weight']).transpose(1,2)
        u, v, tail = a.split((32,32,192),-1)
        c, s = rope
        return torch.cat((u*c-v*s,v*c+u*s,tail),-1)
    q = rotate(q, 'attn_q')
    k = rotate(k, 'attn_k').repeat_interleave(4,1)
    v = v.transpose(1,2).repeat_interleave(4,1)
    y = F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2)
    return linear((y*gate.sigmoid()).flatten(2),w['attn_output.weight'])


def layers(x, weights, start, stop, levels, valid):
    b,t,_ = x.shape
    angle = torch.arange(t,device=x.device)[:,None] * (1e7 ** (-torch.arange(32,device=x.device)/32))
    rope = angle.cos(), angle.sin()
    dropped = torch.zeros(b, device=x.device)
    for i in range(start,stop):
        prefix = f'blk.{i}.'
        w = {key[len(prefix):]: val for key,val in weights.items() if key.startswith(prefix)}
        x = x + mixer(norm(x,w['attn_norm.weight']), w, i, rope)
        h = norm(x,w['post_attention_norm.weight'])
        a = F.silu(linear(h,w['ffn_gate.weight'])) * linear(h,w['ffn_up.weight'])
        blocks = a.reshape(b,t,7,16,32)
        peak = blocks.abs().amax(-1)
        # The local shader compares fp16 Q8_1 block scales per 512 channels.
        scale = (peak / 127).half().float()
        drop = scale < (scale.amax(-1,keepdim=True) * (levels[:,None,None,None] * .001))
        dropped += (drop & valid[:,:,None,None]).sum((1,2,3))
        a = blocks.masked_fill(drop[...,None],0).reshape(b,t,3584)
        x = x + linear(a,w['ffn_down.weight'])
    return x, dropped


def scores(x,w,lengths):
    h = x[torch.arange(len(x),device=x.device), lengths - 1]
    return linear(norm(h,w['output_norm.weight']),w['token_embd.weight'])


def inputs(device):
    lengths = torch.tensor(list(map(len,META['ids'])),device=device)
    ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(r,device=device) for r in META['ids']],batch_first=True)
    return ids, lengths, torch.arange(ids.size(1),device=device)[None,:] < lengths[:,None]


@torch.inference_mode()
def screen(weights, device, grid, batch, out):
    started = time.monotonic()
    ids, lens, valid = inputs(device)
    n = len(lens)
    emb = weights['token_embd.weight'][ids].float()
    zero = torch.zeros(n, device=device)
    h0, _ = layers(emb, weights, 0,12,zero,valid)
    dense, _ = layers(h0, weights, 12,24,zero,valid)
    ref = scores(dense, weights, lens)
    assert torch.isfinite(ref).all()
    gold = ref.argmax(-1)
    print('Dense top IDs',gold.tolist(),flush=True)
    target = ref.log_softmax(-1)
    # The early computation is identical for every late threshold. Reuse it
    # exactly, including the residual activations for every position.
    cache,counts = [],[]
    for i in range(0,len(grid),batch):
        part = grid[i:i+batch]
        e = torch.tensor(part,device=device).repeat_interleave(n)
        x,c = layers(emb.repeat(len(part),1,1),weights,0,12,e,valid.repeat(len(part),1))
        cache.append(x.view(len(part),n,*x.shape[1:]))
        counts.append(c.view(len(part),n))
    cache,counts = torch.cat(cache),torch.cat(counts)
    total = len(grid)**2
    denom = lens.float() * 112 * 24
    records = []
    with (out/'screen.csv').open('w',newline='') as f:
        names = ['early_permille','late_permille','mean_kl','worst_kl','top1_matches','min_cosine','blocks_pruned_fraction','holdout_top1','holdout_mean_kl']
        writer = csv.DictWriter(f,fieldnames=names)
        writer.writeheader()
        for base in range(0,total,batch):
            indices = list(range(base,min(total,base+batch)))
            early = [k//len(grid) for k in indices]
            late = [grid[k%len(grid)] for k in indices]
            m = len(indices)
            start = cache[early].flatten(0,1)
            thresholds = torch.tensor(late,device=device).repeat_interleave(n)
            h,c = layers(start,weights,12,24,thresholds,valid.repeat(m,1))
            logits = scores(h,weights,lens.repeat(m)).reshape(m,n,-1)
            kl = (target.exp() * (target - logits.log_softmax(-1))).sum(-1).clamp_min(0)
            match = (logits.argmax(-1) == gold).float()
            cosine = F.cosine_similarity(logits,ref[None],dim=-1)
            frac = (counts[early]+c.reshape(m,n))/denom
            split = max(1,2*n//3)
            metrics = torch.stack([kl[:,:split].mean(1),kl[:,:split].amax(1),
                 match[:,:split].sum(1),cosine[:,:split].amin(1),frac[:,:split].mean(1),
                 match[:,split:].sum(1),kl[:,split:].mean(1)],dim=1).tolist()
            for j,values in enumerate(metrics):
                if not all(math.isfinite(x) for x in values):
                    raise ArithmeticError(f'Nonfinite metrics at config {base+j}')
                row = dict(zip(names,[grid[early[j]],late[j],*values]))
                writer.writerow(row)
                records.append(row)
            if base == 0 or base//batch % 10 == 0 or len(records)==total:
                f.flush()
                report = dict(completed=len(records),target=total,device=device,
                              seconds=round(time.monotonic()-started,1),model_sha256=META['sha'])
                (out/'progress.json').write_text(json.dumps(report))
                print('PROGRESS',json.dumps(report),flush=True)
    assert len({(r['early_permille'],r['late_permille']) for r in records}) == total
    eligible = [r for r in records if r['top1_matches']==split and r['min_cosine']>=.99
                and r['worst_kl']<=.02 and r['blocks_pruned_fraction']>0]
    ranked = sorted(eligible,key=lambda r:(-r['blocks_pruned_fraction'],r['mean_kl']))
    summary = dict(report,screen_prompts=split,holdout_prompts=n-split,
                   eligible=len(eligible),shortlist=ranked[:25],dense_top_ids=gold.tolist(),
                   note='CUDA Q8_0 unpacked matmuls with dynamic FFN masking. Screen only. Requires Iris Xe validation.')
    (out/'shortlist.json').write_text(json.dumps(summary,indent=2))
    print('COMPLETE',total,'eligible',len(eligible),flush=True)


if __name__ == '__main__':
    if not torch.cuda.is_available():
        raise RuntimeError('A Kaggle GPU is required')
    print('Accelerator:',torch.cuda.get_device_name(0),flush=True)
    model = next(Path('/kaggle/input').rglob('Qwen3.5-0.8B-Q8_0.gguf'))
    weights = load(model,'cuda')
    print('Q8 GGUF verified:',META['sha'],flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    screen(weights, 'cuda', list(range(1,101)), 16, Path('/kaggle/working'))
