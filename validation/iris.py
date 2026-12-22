"""One-stream local Q8 evaluation. Only sandboxed coding exercises run code."""
import ast, contextlib, csv, json, os, re, socket, statistics, subprocess, sys, threading, time
import urllib.request as req
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'build/retest'
BIN = OUT/'bin/tfactory'
MODEL = Path.home()/'models/Qwen3.5-0.8B-Q8_0.gguf'
GT = Path('/sys/class/drm/card1/gt/gt0')
TEMP = Path('/sys/class/thermal/thermal_zone4/temp')
POWER = Path('/sys/class/powercap/intel-rapl-mmio:0/constraint_0_power_limit_uw')
THROTTLE = Path('/sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count')
def num(p):
    try: return int(Path(p).read_text())
    except (OSError,ValueError): return None

def cool():
    for _ in range(120):
        if num('/sys/class/power_supply/ADP1/online')!=1: raise RuntimeError('AC disconnected')
        if num(TEMP)<=68000: return
        time.sleep(1)
    raise RuntimeError('Cooling timeout')

def env(profile,stats=False):
    e={k:v for k,v in os.environ.items() if not k.startswith(('TF_','TFACTORY_','LLAMA_ARG_'))}
    if profile!='dense':
        if profile.startswith('ga:'):
            pair=profile[3:]
            a,b=map(int,pair.split(','))
            assert 0<=a<=500 and 0<=b<=500
            e['TF_XE_PRUNE_GDN_ATTN']=pair
        else:
            pair=profile[3:] if profile.startswith('el:') else profile
            a,b=map(int,pair.split(','))
            assert 0<=a<=500 and 0<=b<=500
            e['TF_XE_PRUNE_PAIR']=pair
        if stats: e['TF_XE_COUNT_BLOCKS']='1'
    return e

def write(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=1))
    tmp.replace(path)

def stats_from_log(log):
    counts = re.findall(r'XE_BLOCKS early=(\d+)/(\d+) late=(\d+)/(\d+) shared_skipped=(\d+)/(\d+)',log)
    if not counts:return {}
    a,b,c,d,e,f=map(sum,zip(*[list(map(int,x)) for x in counts]))
    if not b or not d or not f:raise ValueError('missing block counts')
    return dict(early=[a,b],late=[c,d],masked=(a+c)/(b+d),shared_skipped=[e,f],shared_fraction=e/f)

def probe(profile):
    cool()
    path=OUT/f'probe_{profile}.txt'
    p=subprocess.run([BIN,'--model',MODEL,'--check','--tokens','8','The capital of Japan is'],
        capture_output=True,text=True,env=env(profile,True),timeout=120)
    log=p.stdout+'\n'+p.stderr
    path.write_text(log)
    scores=re.findall(r'Logit cosine ([\d.]+) \| CPU top (\d+) \| Xe top (\d+)',log)
    row=dict(profile=profile,rc=p.returncode,checks=scores,**stats_from_log(log))
    row['passed']=p.returncode==0 and len(scores)==3 and all(float(x)>=.99 and a==b for x,a,b in scores)
    if profile!='dense' and not row.get('early'):raise RuntimeError(log[-800:])
    write(path.with_suffix('.json'),row)
    print('probe',profile,row,flush=True)
    return row

@contextlib.contextmanager
def server(profile,label,stats):
    cool()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    url=f'http://127.0.0.1:{port}'
    with (OUT/(label+'.log')).open('w') as output:
        p=subprocess.Popen([BIN,'serve','--conversation','--port',str(port),'-tb','1','-tbd','1','--no-warmup'],
                          stdout=output,stderr=subprocess.STDOUT,env=env(profile,stats))
        try:
            for _ in range(240):
                if p.poll() is not None:raise RuntimeError('Server stopped: '+label)
                try:
                    with req.urlopen(url+'/health',timeout=1) as r:
                        if r.status==200:break
                except OSError:time.sleep(.25)
            else:raise RuntimeError('server startup timeout')
            yield url
        finally:
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=15)
                except subprocess.TimeoutExpired:p.kill();p.wait()

def measure(url,messages,n,seed=73,**extra):
    payload=dict(messages=messages,max_tokens=n,temperature=0.7,seed=seed,cache_prompt=False,
                 chat_template_kwargs={'enable_thinking':False})
    payload.update(extra)
    stop=threading.Event()
    samples=[]
    def monitor():
        while not stop.is_set():
            samples.append([round(time.monotonic(),3),num(TEMP),num(POWER),num(GT/'rps_act_freq_mhz'),
                            num(GT/'throttle_reason_pl1'),num(GT/'throttle_reason_thermal'),num(THROTTLE),
                            num('/sys/class/hwmon/hwmon5/fan1_input')])
            stop.wait(.2)
    t=threading.Thread(target=monitor);t.start()
    start=time.monotonic()
    try:
        request=req.Request(url+'/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        with req.urlopen(request,timeout=300) as response: obj=json.load(response)
    finally:
        stop.set();t.join()
    timing=obj['timings'];choice=obj['choices'][0]
    return dict(message=choice['message'],stop=choice['finish_reason'],timing=timing,
                wall_s=time.monotonic()-start,samples=samples)

def grade_python(text,name,tests):
    # No generated code is run on the host. Require a single plain function,
    # use a new network and filesystem namespace, and compare returned data here.
    blocks=re.findall(r'```(?:python|py)?\s*\n([\s\S]*?)```',text,re.I)
    src=blocks[0] if blocks else text.strip()
    try: tree=ast.parse(src)
    except SyntaxError:return 'syntax',0
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef) or tree.body[0].name!=name:
        return 'format',0
    if any(isinstance(k,(ast.Import,ast.ImportFrom,ast.Global,ast.Nonlocal)) or
           isinstance(k,ast.Attribute) and k.attr.startswith('_') or
           isinstance(k,ast.Name) and k.id.startswith('_') for k in ast.walk(tree)):
        return 'restricted',0
    cmd=['prlimit','--cpu=2','--as=201326592','--fsize=1048576','--nofile=24','--','bwrap',
        '--unshare-all','--die-with-parent','--new-session','--clearenv','--ro-bind','/usr','/usr',
        '--symlink','usr/lib64','/lib64','--symlink','usr/lib','/lib','--dev','/dev','--proc','/proc',
        '--tmpfs','/tmp','--chdir','/tmp','/usr/bin/python3','-IS','-c',
        'import json,sys\ns,c=json.load(sys.stdin)\nd={"__builtins__":{k:getattr(__import__("builtins"),k) for k in "abs all any bool dict enumerate filter float int isinstance len list map max min range reversed round set sorted str sum tuple zip".split()}}\nexec(s,d)\nresults=[]\nfor a in c:\n try:\n  before=json.dumps(a); v=d["'+name+'"](*a); results.append([before==json.dumps(a),v])\n except Exception: results.append([False,None])\nprint(json.dumps(results))']
    try:
        p=subprocess.run(cmd,input=json.dumps([src,[a for a,_ in tests]]),capture_output=True,text=True,timeout=4)
        if p.returncode!=0:return 'runtime',0
        got=json.loads(p.stdout)
        count=sum(ok and type(x)==type(b) and x==b for (ok,x),(_,b) in zip(got,tests))
        return ('pass' if count==len(tests) else 'wrong'),count
    except (ValueError,TypeError,subprocess.TimeoutExpired):return 'invalid',0

CODE={
'unique':('unique(xs) returns a list with duplicate integers removed in first occurrence order. Do not modify xs.',
 [([[]],[]),([[3,1,3,2]],[3,1,2]),([[-1,0,-1]],[-1,0]),([[1,1]],[1]),([[5,4,3]],[5,4,3])]),
'longest':('longest(words) returns the first longest string or an empty string for an empty list.',
 [([[]],''),([['a','b']],'a'),([['cat','elephant','bear']],'elephant'),([['','']],''),([['hi','bye','cat']],'bye')]),
'rotate':('rotate(xs, k) returns a list of integers rotated right by k places. Handle empty lists, negative k, and k greater than the length.',
 [([[],1],[]),([[1,2,3],1],[3,1,2]),([[1,2,3],-1],[2,3,1]),([[1,2],4],[1,2]),([[0,1],3],[1,0])])}
CHAT=['I have a free evening and want to learn a new skill. What would you suggest? Keep it short.',
'What can I do with just a pencil and paper? Give me one exercise.','How will I know if I am improving?']
def user(s):return dict(role='user',content=s)

def save_result(url,label,results,key,msg,limit,**kw):
    r=measure(url,msg,limit,**kw)
    results[key]=r
    write(OUT/(label+'.json'),results)
    print(label,key,r['timing']['predicted_n'],round(r['timing']['predicted_per_second'],2),r['stop'],flush=True)
    return r['message']

def suite(profile,mode):
    label=mode+'_'+profile
    data={'profile':profile}
    with server(profile,label,mode=='count') as url:
        def ask(k,m,n,**kwargs):return save_result(url,label,data,k,m,n,**kwargs)
        if mode in ('chat','repeat','count','full'):
            msgs=[]
            for i,q in enumerate(CHAT):
                msgs.append(user(q))
                msgs.append(ask('chat'+str(i),msgs,160,cache_prompt=True))
        if mode in ('full','quality'):
            for name,(desc,tests) in CODE.items():
                reply=ask(name,[user('Write only one Python function. No imports, no explanation or examples. '+desc)],224,seed=42)
                data[name]['grade']=grade_python(reply['content'],name,tests)
                write(OUT/(label+'.json'),data)
            for i,(q,ans) in enumerate([('What is 17 times 13? Reply with the number only.','221'),
                    ('Name the capital of Japan. One word only.','tokyo'),('Reverse the letters in planet. One word only.','tenalp'),
                    ('Return only a JSON object with the key answer and the integer seven as its value.',{'answer':7})]):
                reply=ask('qa'+str(i),[user(q)],24,seed=42)
                text=reply['content'].strip().lower().rstrip('.')
                if isinstance(ans,dict):
                    try:text=json.loads(text)
                    except ValueError:pass
                data['qa'+str(i)]['pass']=text==ans
            tool=dict(type='function',function=dict(name='lookup_order',description='Check an order by ID',
                parameters=dict(type='object',properties={'id':{'type':'string'}},required=['id'])))
            for i,q in enumerate(['Please check the status of order AB123.','Tell me a short joke.']):
                reply=ask('tool'+str(i),[user(q)],64,seed=42,tools=[tool])
                calls=reply.get('tool_calls') or []
                try:ok=not calls if i else len(calls)==1 and calls[0]['function']['name']=='lookup_order' and json.loads(calls[0]['function']['arguments'])=={'id':'AB123'}
                except (KeyError,TypeError,ValueError):ok=False
                data['tool'+str(i)]['pass']=ok
        if mode=='js':
            from jscheck import JS,grade_js
            for name,(desc,tests) in JS.items():
                reply=ask(name,[user('Only output the JavaScript function. No prose or examples. '+desc)],192,seed=42)
                data[name]['grade']=grade_js(reply['content'],name,tests)
        if mode=='story':
            msgs=[user('hi')]
            msgs.append(ask('greeting',msgs,48,seed=42,cache_prompt=True))
            msgs.append(user('Generate me a 1000Tokens story'))
            ask('story',msgs,1000,seed=42,cache_prompt=True)
        if mode=='long':
            text='\n'.join(f'Memo {i}: project planning and team meetings are on Friday.' for i in range(700))
            ask('long',[user('The reference code is ZEBRA42.\n'+text+'\nWhat was the reference code? Only give the code.')],32)
    data['counts']=stats_from_log((OUT/(label+'.log')).read_text())
    write(OUT/(label+'.json'),data)

if __name__=='__main__':
    mode=sys.argv[1]
    for p in sys.argv[2:]:
        if mode=='probe':probe(p)
        else:suite(p,mode)
