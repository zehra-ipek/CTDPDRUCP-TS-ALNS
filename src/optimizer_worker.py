import argparse, json, time
from dataclasses import asdict
from pathlib import Path
from copy import deepcopy

def main():
    from batch_runner import ALGORITHMS, check, save, save_convergence
    from config import Config
    from data_loader import load_instance
    from distance import DistanceMatrix
    from efprc import EFPRC
    from objective import ObjectiveCalculator
    p=argparse.ArgumentParser(); p.add_argument('instance'); p.add_argument('config'); p.add_argument('algorithm',choices=ALGORITHMS); p.add_argument('seed',type=int); p.add_argument('output'); p.add_argument('--quick',action='store_true'); a=p.parse_args()
    out=Path(a.output); out.mkdir(parents=True,exist_ok=False)
    cfg=Config(a.config); inst=load_instance(a.instance); matrix=DistanceMatrix(inst); obj=ObjectiveCalculator(inst,cfg,matrix)
    save(out/'config_used.json',cfg.data)
    print('Constructing EFPRC...',flush=True); start=time.monotonic(); s=EFPRC(inst,cfg,matrix,seed=a.seed).run(); initial=s['solution']; cost=check(obj,initial); save(out/'initial.json',asdict(initial))
    kw=dict(initial_solution=deepcopy(initial),verbose=True)
    if a.quick: kw.update({'iterations':1,'ant_count':1} if a.algorithm=='pure_aco' else {'iterations':5} if a.algorithm=='pure_alns' else {'aco_iterations':1,'ant_count':1,'alns_iterations':5} if a.algorithm=='aco_alns' else {'max_iterations':3,'neighborhood_size':3,'alns_iterations':5})
    elif a.algorithm=='pure_alns': kw['iterations']=cfg.data['alns']['iterations']
    print('Optimizing...',flush=True); r=ALGORITHMS[a.algorithm](inst,cfg,matrix,seed=a.seed).run(**kw)
    if not r['success']: raise RuntimeError('Optimization failed')
    final=r['solution']; value=check(obj,final); save_convergence(out/'convergence.csv',a.algorithm,r); save(out/'solution.json',asdict(final)); save(out/'result.json',dict(instance=Path(a.instance).name,algorithm=a.algorithm,seed=a.seed,quick=a.quick,initial_cost=cost,final_cost=value,elapsed_seconds=r['elapsed_time'],total_seconds=time.monotonic()-start,feasible=True)); print('Completed',flush=True)
if __name__=='__main__': main()
