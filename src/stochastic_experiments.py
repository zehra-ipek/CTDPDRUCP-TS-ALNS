"""Paired strategy evaluation using externally prepared, documented plans.
E stops on an infeasible remaining sortie instead of truncating.
"""
import argparse, csv, json
from pathlib import Path
from config import Config
from data_loader import load_instance, load_solution
from distance import DistanceMatrix
from monte_carlo import run_trials
from stochastic_metrics import summarize
from stochastic_exporter import export

PROFILES = ('deterministic', 'discrete_absence', 'low_variance', 'high_variance', 'bimodal')

def evaluate(instance, config, matrix, plan_a, plan_b, output, profile, trials=100, seed=0, runner=run_trials):
    if profile not in PROFILES or trials < 1:
        raise ValueError('Invalid profile or trial count')
    if profile == 'deterministic' and any(p != 1 for c in instance.customers for p in c.home_probabilities):
        raise ValueError('Deterministic profile requires all probabilities equal to 1')
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    if (root/'stochastic_montecarlo_results.csv').exists():
        raise ValueError('Output already exists; use a new directory')
    summaries=[]
    # A/B hold execution policy fixed; C/D hold proactive plan fixed.
    # Reuse A results for C, rather than rerunning identical trials.
    a = runner(instance, config, matrix, plan_a, trials=trials, seed=seed, reactive=True)
    b = runner(instance, config, matrix, plan_b, trials=trials, seed=seed, reactive=True)
    d = runner(instance, config, matrix, plan_a, trials=trials, seed=seed, reactive=False)
    e = runner(instance, config, matrix, plan_a, trials=trials, seed=seed, reactive=False, allow_truncation=False)
    for strategy, rows in [('A',a),('B',b),('C',a),('D',d),('E',e)]:
        if len(rows)!=trials or {r['trial'] for r in rows}!=set(range(trials)):
            raise ValueError('Incomplete trial identifiers')
        summary=export(rows,root/strategy)
        summaries.append(dict(profile=profile,strategy=strategy,status='evaluated',seed=seed,**summary))
    fields=list(dict.fromkeys(k for r in summaries for k in r))
    with (root/'stochastic_montecarlo_results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(summaries)
    return summaries

def main():
    p=argparse.ArgumentParser()
    for name in ('instance','config','plan-a','plan-b','output'): p.add_argument('--'+name,required=True)
    p.add_argument('--profile',choices=PROFILES,required=True)
    p.add_argument('--trials',type=int,default=100); p.add_argument('--seed',type=int,default=0)
    p.add_argument('--confirm-plans',action='store_true',help='Confirm A is probability-aware and B excludes probability-aware planning')
    a=p.parse_args()
    if not a.confirm_plans: p.error('Verified A/B plans required')
    i=load_instance(a.instance); c=Config(a.config)
    print(json.dumps(evaluate(i,c,DistanceMatrix(i),load_solution(a.plan_a),load_solution(a.plan_b),a.output,a.profile,a.trials,a.seed),indent=2))
if __name__=='__main__': main()
