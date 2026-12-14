"""Analyse completed batch runs without rerunning optimizers."""
import argparse
import csv
import math
import statistics
from pathlib import Path

ALGORITHMS = ('pure_aco', 'pure_alns', 'aco_alns', 'ts_alns')

def analyse(rows):
    groups = {}
    for row in rows:
        key = (row['instance'], int(row['seed']))
        name = row['algorithm']
        if name not in ALGORITHMS or name in groups.setdefault(key, {}):
            raise ValueError(f'Unknown or duplicate run: {key}, {name}')
        groups[key][name] = row
    details = []
    for (instance, seed), group in sorted(groups.items()):
        valid = {}
        for name, row in group.items():
            if row['status'] == 'success':
                values = tuple(float(row[k]) for k in ('initial_cost','final_cost','elapsed_seconds'))
                if not all(math.isfinite(v) for v in values) or min(values) < 0 or values[0] == 0:
                    raise ValueError(f'Invalid metrics: {instance}, {name}')
                valid[name] = values
        if valid and max(v[0] for v in valid.values()) - min(v[0] for v in valid.values()) > 1e-8:
            raise ValueError(f'Unequal initial costs: {instance}, {seed}')
        complete = len(valid) == len(ALGORITHMS)
        best = min((v[1] for v in valid.values()), default=math.inf)
        ref = valid.get('aco_alns')
        for name in ALGORITHMS:
            d = dict(instance=instance, seed=seed, algorithm=name, status=group.get(name, {}).get('status','missing'), complete_group=complete, initial_cost='', final_cost='', elapsed_seconds='', improvement_pct='', gap_vs_aco_pct='', speed_saving_pct='', best_in_complete_group='')
            if name in valid:
                i,f,t = valid[name]
                d.update(initial_cost=i,final_cost=f,elapsed_seconds=t,improvement_pct=100*(i-f)/i)
                if ref and ref[1]>0: d['gap_vs_aco_pct']=100*(f-ref[1])/ref[1]
                if ref and ref[2]>0: d['speed_saving_pct']=100*(ref[2]-t)/ref[2]
                if complete: d['best_in_complete_group']=int(abs(f-best)<=1e-8)
            details.append(d)
    summary=[]
    for name in ALGORITHMS:
        subset=[d for d in details if d['algorithm']==name]
        paired=[d for d in subset if d['complete_group']]
        def avg(k):
            vals=[d[k] for d in paired if d[k]!='']
            return statistics.mean(vals) if vals else ''
        summary.append(dict(algorithm=name, observed_groups=len(subset), successful=sum(d['status']=='success' for d in subset), failed=sum(d['status']=='failed' for d in subset), missing=sum(d['status']=='missing' for d in subset), complete_groups=len(paired), mean_cost=avg('final_cost'), mean_seconds=avg('elapsed_seconds'), mean_improvement_pct=avg('improvement_pct'), mean_gap_vs_aco_pct=avg('gap_vs_aco_pct'), mean_speed_saving_pct=avg('speed_saving_pct'), best_count=sum(d['best_in_complete_group'] for d in paired)))
    return details,summary

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--output',required=True); a=p.parse_args()
    with open(a.input,newline='') as f: details,summary=analyse(list(csv.DictReader(f)))
    if not details: raise ValueError('No runs found')
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('all_instances_summary.csv',details),('algorithm_summary.csv',summary)]:
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'Analysis saved to {out}; complete groups: {summary[0]["complete_groups"]}')
if __name__=='__main__': main()
