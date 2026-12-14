from test_residual_feasibility import sim, validator, matrix, evaluator, config
from local_destroy_repair import LocalDestroyRepair
from copy import deepcopy
import random

original=deepcopy(sim.routes.solution)
operators=LocalDestroyRepair(sim.routes,validator,matrix,sim)
for d in ('D1','D2','D3','D4'):
    for r in ('R1','R2','R3'):
        candidate=operators.generate_candidate(original,1,2,random.Random(0),d,r)
        assert candidate is not None and validator.is_valid(candidate),(d,r)
        print(d,r,'protection passed',evaluator.evaluate(candidate)['feasible'])
assert original==sim.routes.solution
assert operators.destroy_weights==(1.,1.,1.,1.)
assert operators.repair_weights==(1.,1.,1.)
assert evaluator.evaluate(original)['z_fail_expected']==0
from dataclasses import replace
old_instance=sim.instance
old_execution_instance=sim.execution.instance
old=config.data['deterministic']
try:
    config.data['deterministic']=False
    sim.instance=replace(old_instance,customers=tuple(replace(c,home_probabilities=(0.7,)*8) for c in old_instance.customers))
    sim.execution.instance=sim.instance
    result=evaluator.evaluate(original)
    assert result['feasible'] and result['z_fail_expected']>0,result
    assert abs(result['z_total']-result['z_truck']-result['z_drone']-result['z_fail_expected'])<1e-9
    print('Stochastic expected recourse passed',result['z_fail_expected'])
finally:
    config.data['deterministic']=old
    sim.instance=old_instance
    sim.execution.instance=old_execution_instance
print('ALL FAST ALNS UPGRADE TESTS PASSED')
