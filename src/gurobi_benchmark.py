"""Report signed deviations from published Table 5, not a new Gurobi solve."""
import argparse, csv, math, re
from pathlib import Path

# Table 5: Gurobi objective, status, seconds, reported MIP gap percent.
DATA = '''8 1 c 29.294 Opt 38.12 0
8 1 r 30.965 Opt 6.27 0
8 1 m 27.975 Opt 126.55 0
10 1 c 33.373 Opt 20.31 0
10 1 r 37.395 Opt 84.37 0
10 1 m 32.235 Fea 40.42 .35
12 1 c 31.139 Fea 3600 13.90
12 1 r 33.424 Fea 3600 8.98
12 1 m 29.475 Fea 3600 7.97
15 1 c 34.812 Fea 3600 2.11
15 1 r 38.909 Fea 3600 11.57
15 1 m 35.238 Fea 3600 3.59
16 1 c 33.007 Fea 3600 15.01
16 1 r 36.297 Fea 3600 13.67
16 1 m 31.048 Fea 3600 8.16
18 2 c 36.896 Fea 3600 6.85
18 2 r 37.393 Fea 3600 8.73
18 2 m 36.359 Fea 3600 8.10
20 2 c 38.626 Fea 3600 7.33
20 2 r 40.062 Fea 3600 9.58
20 2 m 37.726 Fea 3600 5.66'''
REF = {}
for line in DATA.splitlines():
    n,v,k,z,status,t,g = line.split()
    REF[f'{n}c-{v}v-{k}'] = (float(z),status,float(t),float(g))

def key(name):
    m = re.fullmatch(r'small_(\d+)c_(\d+)v_seed([123])', name)
    if not m: return None
    n,v,s = m.groups()
    return f'{n}c-{v}v-'+{'1':'c','2':'r','3':'m'}[s]

def report(source, output):
    with open(source,newline='') as f: rows=list(csv.DictReader(f))
    out=[]; seen=set()
    for r in rows:
        k=key(r['instance'])
        if k not in REF or r['algorithm'] not in ('aco_alns','ts_alns'): continue
        identity=(k,r['seed'],r['algorithm'])
        if identity in seen: raise ValueError(f'Duplicate run: {identity}')
        seen.add(identity)
        z,status,t,g=REF[k]
        ok=r['status']=='success'
        cost=float(r['final_cost']) if ok else None
        if ok and not math.isfinite(cost): raise ValueError('Nonfinite cost')
        out.append(dict(instance=k,seed=r['seed'],algorithm=r['algorithm'],run_status=r['status'],gurobi_objective=z,gurobi_status=status,gurobi_seconds=t,gurobi_mip_gap_percent=g,final_cost=cost,elapsed_seconds=r['elapsed_seconds'],signed_reference_deviation_percent=100*(cost-z)/z if ok else None,model_equivalence_verified=False,error=r.get('error','')))
    if not out: raise ValueError('No matching benchmark runs')
    p=Path(output); p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f'{len(out)} rows; {len(set(r["instance"] for r in out))}/21 instances represented; {sum(r["run_status"]=="success" for r in out)} successful. Published reference only; model equivalence not verified.')
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--runs',required=True); p.add_argument('--output',required=True); a=p.parse_args(); report(a.runs,a.output)
