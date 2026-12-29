"""Peak and resident process memory through a public import, in KiB, on Linux."""
import os
import sys

CASES=("sdim","stim","xtim","pymatching","quickqudits","stim+pymatching")

def read():
    with open("/proc/self/status") as f:
        s={k[:-1]:int(v) for k,v,w in (p.split() for p in f if p.startswith(("VmRSS:", "VmHWM:"))) if w=="kB"}
    with open("/proc/self/smaps_rollup") as f:
        s["smaps_Rss"]=next(int(x.split()[1]) for x in f if x.startswith('Rss:'))
    return s

def worker():
    from importlib import import_module
    case=sys.argv[2]
    scope=sys.argv[3]
    actual=case.split("+")
    assert case in CASES and not set(actual).intersection(sys.modules)
    if case=="sdim":
        path=sys.argv[4]
        sys.path[:0]=[path,os.path.join(path,"shepherd","src")]
    before=read()
    if scope=="numpy":
        import_module('numpy')
    baseline=read()
    assert not set(actual).intersection(sys.modules)
    for name in actual:
        import_module(name)
    after=read()
    loaded=[k for k in ("numpy","numba","scipy","sdim._native","stim") if k in sys.modules]
    if case=="sdim":assert os.path.dirname(os.path.dirname(sys.modules['sdim'].__file__))==path
    from importlib.metadata import version
    import json
    print(json.dumps(dict(tool=case,scope=scope,python=sys.version.split()[0],versions={k:version(k) for k in actual+["numpy"]},
                          initial=before,baseline=baseline,imported=after,loaded=loaded)))

def main():
    import json,subprocess
    from pathlib import Path
    repo=Path(sys.argv[1]).resolve()
    out=Path(sys.argv[2])
    cpu=max(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{cpu})
    with out.open("x") as log:
        for run in range(12):
            cases=CASES[run//2:]+CASES[:run//2]
            for slot,name in enumerate(cases[::-1] if run%2 else cases):
                py=os.environ["GRID_PYTHON_"+name.split("+")[-1].upper()]
                for scope in (('direct','numpy') if (slot+run//2)%2==0 else ('numpy','direct')):
                    cmd=[py,"-IB",os.path.abspath(__file__),"--worker",name,scope,str(repo)]
                    raw=subprocess.check_output(cmd,text=True,timeout=150)
                    x=json.loads(raw)
                    assert x["tool"]==name and x["scope"]==scope
                    print(json.dumps(dict(run=run,position=slot,**x)),file=log,flush=True)
            print(run,'done',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='--worker':worker()
    else:main()
