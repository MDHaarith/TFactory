"""Resume sequential, AC-only local TPS trials. Intelligence tests run on Kaggle."""
import fcntl
import json
import statistics
import subprocess
import time
import traceback
from iris import OUT,BIN,num,probe,suite,write,env,cool,TEMP

def complete(mode,p):
    file=OUT/f'{mode}_{p}.json'
    if not file.is_file():return False
    d=json.loads(file.read_text())
    return 'passed' in d if mode=='probe' else 'counts' in d

def wait_power():
    while num('/sys/class/power_supply/ADP1/online')!=1 or num(TEMP)>68000:
        time.sleep(5)

def plan():
    # Local Iris Xe runs ONLY TPS & hardware-dispatch trials for shortlisted
    # candidates; intelligence, coding, and tool-calling run on Kaggle GPU.
    shortlist=json.loads((OUT/'screen-source/shortlist.json').read_text())['shortlist']
    initial=['dense','14,53','51,71','32,32','100,100']
    candidates=list(dict.fromkeys(initial+[f"{r['early_permille']},{r['late_permille']}" for r in shortlist]))
    joint=OUT/'joint.json'
    if joint.exists():
        # Include the highest-ranked survivors from Kaggle intelligence screening.
        for r in json.loads(joint.read_text())[:5]:
            key=f"{r['early']},{r['late']}"
            if key not in candidates:candidates.append(key)
    rsi20k=OUT/'rsi20k_winners.json'
    if rsi20k.exists():
        for r in json.loads(rsi20k.read_text())[:10]:
            key=r['profile']
            if key not in candidates:candidates.append(key)
    tasks=[('probe',p) for p in candidates[:5]]
    tasks.extend(('chat',p) for p in candidates)
    tasks.extend(('repeat',p) for p in reversed(candidates))
    tasks.extend(('story',p) for p in candidates[:5])
    tasks.extend(('long',p) for p in candidates[:5])
    tasks.extend(('count',p) for p in candidates[:5])
    return list(dict.fromkeys(tasks))

def main():
    lock=(OUT/'battery.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    failures={}
    while True:
        tasks=plan()
        todo=[(mode,p) for mode,p in tasks if not complete(mode,p) and failures.get((mode,p),0)<2]
        done=sum(complete(m,p) for m,p in tasks)
        state=dict(total=len(tasks),completed=done,next=todo[:1],failed=[k for k in failures if failures[k]>=2])
        write(OUT/'battery.json',state)
        if not todo:break
        mode,p=todo[0]
        wait_power()
        try:
            if mode=='probe':probe(p)
            else:suite(p,mode)
            print('finished',mode,p,flush=True)
        except Exception:
            traceback.print_exc()
            failures[mode,p]=failures.get((mode,p),0)+1
            time.sleep(5)
    print(state,flush=True)

if __name__=='__main__':
    main()
