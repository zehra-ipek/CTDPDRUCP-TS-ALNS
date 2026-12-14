from tempfile import TemporaryDirectory
from types import SimpleNamespace
from stochastic_experiments import evaluate
calls=[]
def fake(i,c,m,s,trials,seed,reactive,allow_truncation=True):
    calls.append((s,seed,reactive,allow_truncation))
    return [dict(trial=t,success=True,total_cost=10,attempted=2,failed=0,pending=0,online_seconds=0) for t in range(trials)]
with TemporaryDirectory() as root:
    i=SimpleNamespace(customers=[SimpleNamespace(home_probabilities=[1]*8)])
    rows=evaluate(i,None,None,'A','B',root,'deterministic',3,7,fake)
    assert calls==[('A',7,True,True),('B',7,True,True),('A',7,False,True),('A',7,False,False)]
    assert rows[0]['mean_cost']==rows[2]['mean_cost']==10
    assert rows[-1]['status']=='evaluated'
print('STOCHASTIC STRATEGY ROUTING TEST PASSED')
