"""Check all paired Kaggle metrics, including held-out responses."""
from pathlib import Path
import json,csv,math
root=Path(__file__).resolve().parents[1]/'build'
def read(folder):
    summary=json.loads((folder/'shortlist.json').read_text())
    rows=list(csv.DictReader((folder/'screen.csv').open()))
    table={(int(r['early_permille']),int(r['late_permille'])):{k:float(v) for k,v in r.items()} for r in rows}
    assert len(rows)==10000 and set(table)=={(a,b) for a in range(1,101) for b in range(1,101)}
    assert all(math.isfinite(v) for r in table.values() for v in r.values())
    assert summary['completed']==10000
    return summary,table

def passes(r):
    return r['top1_matches']==8 and r['min_cosine']>=.99 and r['worst_kl']<=.02 and r['blocks_pruned_fraction']>0

if __name__=='__main__':
    s1,first=read(root/'retest/screen-source')
    s2,second=read(root/'retest/kaggle-out')
    assert s1['model_sha256']==s2['model_sha256']
    kept=[]
    combined=[]
    for key,a in first.items():
        b=second[key]
        strict=passes(a) and a['holdout_top1']==4 and passes(b) and b['holdout_top1']==4 and b['holdout_worst_kl']<=.02 and b['holdout_min_cosine']>=.99
        info=dict(early=key[0],late=key[1],first_screen=passes(a),first_holdout=a['holdout_top1'],
                  second_screen=passes(b),second_holdout=b['holdout_top1'],strict=strict,
                  first_pruned=a['blocks_pruned_fraction'],second_pruned=b['blocks_pruned_fraction'],
                  code_first_token_hits=b['code_first_token_hits'],fact_first_token_hits=b['fact_first_token_hits'],
                  worst_new_kl=max(b['worst_kl'],b['holdout_worst_kl']))
        combined.append(info)
        if strict:kept.append(info)
    with (root/'retest/combined.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=combined[0]);w.writeheader();w.writerows(combined)
    kept.sort(key=lambda r:min(r['first_pruned'],r['second_pruned']),reverse=True)
    print('Screen passes',s1['eligible'],s2['eligible'],'joint full match',len(kept))
    print('First shortlist still passing',sum(any((r['early'],r['late'])==(t['early_permille'],t['late_permille']) for t in s1['shortlist']) for r in kept))
    print('Top',kept[:2])
    (root/'retest/joint.json').write_text(json.dumps(kept,indent=1))
