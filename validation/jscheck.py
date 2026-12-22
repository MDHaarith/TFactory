"""Run generated JavaScript in an unprivileged, offline bubblewrap process."""
import json,re,subprocess
JS={
    'clamp':('clamp(x, lo, hi) returns x limited to the inclusive interval [lo,hi].',
             [([2,0,4],2),([-1,0,4],0),([9,0,4],4),([0,-5,-1],-1),([1.2,0,3],1.2)]),
    'chunk':('chunk(xs,k) returns consecutive non-overlapping arrays of up to k items. k is positive. Do not mutate xs.',
             [([[],2],[]),([[1],1],[[1]]),([[1,2,3],2],[[1,2],[3]]),([[1,2],3],[[1,2]]),([[1,2,3,4],2],[[1,2],[3,4]])])
}
def grade_js(text,name,tests):
    fences=re.findall(r'```(?:js|javascript)?\s*\n([\s\S]*?)```',text,re.I)
    src=fences[0] if fences else text.strip()
    if name not in JS or not re.search(r'\b'+name+r'\b',src):return ['format',0]
    runner="""const [src,name,args]=JSON.parse(require('fs').readFileSync(0,'utf8'));
const f=require('vm').runInNewContext(src+'\\n;'+name,Object.create(null),{timeout:300,contextCodeGeneration:{strings:false,wasm:false}});
console.log(JSON.stringify(args.map(a=>{try{const s=JSON.stringify(a),r=f(...a);return [s===JSON.stringify(a),r]}catch{return [false,null]}})))"""
    cmd=['prlimit','--cpu=2','--fsize=1048576','--nofile=64','--','bwrap','--unshare-all','--die-with-parent',
         '--new-session','--clearenv','--ro-bind','/usr','/usr','--symlink','usr/lib64','/lib64','--symlink','usr/lib','/lib',
         '--dev','/dev','--proc','/proc','--tmpfs','/tmp','--chdir','/tmp','/usr/bin/node','--max-old-space-size=64','--jitless','-e',runner]
    try:
        p=subprocess.run(cmd,input=json.dumps([src,name,[a for a,_ in tests]]),capture_output=True,text=True,timeout=4)
        if p.returncode:return ['runtime',0]
        score=sum(ok and v==ans and type(v)==type(ans) for (ok,v),(_,ans) in zip(json.loads(p.stdout),tests))
        return ['pass' if score==len(tests) else 'wrong',score]
    except (ValueError,TypeError,subprocess.TimeoutExpired):return ['invalid',0]
