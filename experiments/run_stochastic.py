import argparse,json
from pathlib import Path
from dataclasses import asdict
from config import Config
from data_loader import load_instance
from distance import DistanceMatrix
from stochastic_planning import build_plans
from stochastic_experiments import evaluate

def main():
    p=argparse.ArgumentParser()
    for name in ('instance','config','output'): p.add_argument('--'+name,required=True)
    p.add_argument('--trials',type=int,default=100)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--quick',action='store_true')
    a=p.parse_args(); root=Path(a.output); root.mkdir(parents=True,exist_ok=False)
    i=load_instance(a.instance); c=Config(a.config); m=DistanceMatrix(i)
    budget=dict(max_iterations=1,neighborhood_size=1,alns_iterations=1) if a.quick else {}
    plans=build_plans(i,c,m,seed=a.seed,**budget)
    for k,v in plans.items():
        (root/f'plan_{k}.json').write_text(json.dumps(asdict(v['solution']),indent=2))
    (root/'planning.json').write_text(json.dumps({k:{x:y for x,y in v.items() if x!='solution'} for k,v in plans.items()},indent=2,default=str))
    profile='deterministic' if all(p==1 for x in i.customers for p in x.home_probabilities) else 'discrete_absence'
    print(json.dumps(evaluate(i,c,m,plans['A']['solution'],plans['B']['solution'],root,profile,a.trials,a.seed),indent=2),flush=True)
if __name__=='__main__': main()
