import csv, json, time, statistics, sys
from pathlib import Path
from iris import OUT, CODE

def read(name,default=None):
    path=OUT/name
    return json.loads(path.read_text()) if path.exists() else default

def get(mode,profile):
    d=read(f'{mode}_{profile}.json',{})
    return d if 'counts' in d else {}

def speed(turns):
    if not turns:return None
    times=[t['timing'] for t in turns]
    return round(sum(t['predicted_per_second']*t['predicted_ms'] for t in times)/sum(t['predicted_ms'] for t in times),2)

def data(p):
    probe=read('probe_'+p+'.json',{})
    chat=[d[k] for d in (get('chat',p),get('repeat',p)) if d for k in ('chat0','chat1','chat2')]
    quality=get('quality',p)
    story=get('story',p).get('story')
    long=get('long',p).get('long')
    count=get('count',p).get('counts',{})
    entries=[s for t in chat for s in t['samples']]
    out={'profile':p,'cpu_pass':probe.get('passed'),'min_cosine':min((float(x[0]) for x in probe.get('checks',[])),default=None),
         'probe_mask_pct':round(100*probe.get('masked',0),4) if probe else None,
         'chat_mask_pct':round(100*count['masked'],4) if count else None,
         'weight_blocks_skippable_pct':round(100*count['shared_fraction'],4) if count else None,
         'chat_turns':len(chat),'chat_tps':speed(chat),'chat_capped':sum(t['stop']=='length' for t in chat),
         'story_tps':speed([story]) if story else None,'story_tokens':story['timing']['predicted_n'] if story else None,
         'long_prompt_tokens':long['timing']['prompt_n'] if long else None,
         'long_pp':round(long['timing']['prompt_per_second'],2) if long else None,
         'retrieval': 'ZEBRA42' in long['message']['content'] if long else None}
    if entries:
        out.update(chat_pp=round(sum(t['timing']['prompt_n'] for t in chat)*1000/sum(t['timing']['prompt_ms'] for t in chat),2),
          peak_c=max(a[1] for a in entries)/1000,pl1_pct=round(100*statistics.mean(a[4] for a in entries),1),
          gpu_mhz=round(statistics.mean(a[3] for a in entries)), min_limit_w=min(a[2] for a in entries)/1e6,
          max_limit_w=max(a[2] for a in entries)/1e6,
          throttle_per_sec=round(sum(t['samples'][-1][6]-t['samples'][0][6] for t in chat)/sum(t['wall_s'] for t in chat),2))
    js=get('js',p)
    if js:
        out.update(js_tests_10=sum(js[k]['grade'][1] for k in ('clamp','chunk')),js_tps=speed([js['clamp'],js['chunk']]))
    if quality:
        out.update(python_tests_15=sum(quality[name]['grade'][1] for name in CODE),
                   python_tasks_3=sum(quality[name]['grade'][0]=='pass' for name in CODE),
                   python_tps=speed([quality[name] for name in CODE]),
                   python_capped=sum(quality[name]['stop']=='length' for name in CODE),
                   qa_4=sum(quality['qa'+str(i)]['pass'] for i in range(4)),
                   tools_2=sum(quality['tool'+str(i)]['pass'] for i in range(2)))
    return out

def report():
    profiles=list(dict.fromkeys(['dense','14,53','51,71','32,32','100,100']+
        [p.stem[6:] for p in sorted(OUT.glob('probe_*.json'))]))
    rows=[data(p) for p in profiles]
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/'summary.tmp').open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    (OUT/'summary.tmp').replace(OUT/'summary.csv')
    return rows
if __name__=='__main__':
    if '--watch' not in sys.argv:report()
    else:
        for _ in range(3600):
            report()
            state=read('battery.json',{})
            if state and not state['next']:break
            time.sleep(10)
