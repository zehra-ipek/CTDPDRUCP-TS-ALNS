from scenario_generator import customer_uniform
from stochastic_metrics import summarize
from monte_carlo import run_trials
from pathlib import Path
from config import Config
from data_loader import load_instance
from distance import DistanceMatrix
from models import Solution, VehiclePair, Sortie

assert customer_uniform(0,0,1)==customer_uniform(0,0,1)
assert customer_uniform(0,0,1)!=customer_uniform(0,1,1)
assert all(0<=customer_uniform(0,t,c)<1 for t in range(100) for c in range(20))
root=Path(__file__).resolve().parent.parent/'DATA'/'Parameter Settings'/'S_N100'
i=load_instance(root/'instance_used.json'); c=Config(root/'config_used.json'); m=DistanceMatrix(i)
s=Solution([VehiclePair(1,[0,7,6,9,11,14,2,4,8,1,12,15,13,10,0],[Sortie(1,4,8,[5,3])])],[])
a=run_trials(i,c,m,s,trials=3); b=run_trials(i,c,m,s,trials=3)
for x,y in zip(a,b):
    assert {k:v for k,v in x.items() if not k.endswith('seconds')}=={k:v for k,v in y.items() if not k.endswith('seconds')}
assert c.data['deterministic'] is True
assert summarize(a)['trials']==3
print('MONTE CARLO CORE TESTS PASSED',summarize(a))
