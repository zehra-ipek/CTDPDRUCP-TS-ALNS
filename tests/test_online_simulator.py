from pathlib import Path
from config import Config
from data_loader import load_instance
from distance import DistanceMatrix
from models import Solution, VehiclePair, Sortie
from online_simulator import OnlineSimulator

root=Path(__file__).resolve().parent.parent/'DATA'/'Parameter Settings'/'S_N100'
i=load_instance(root/'instance_used.json')
c=Config(root/'config_used.json')
m=DistanceMatrix(i)
s=Solution([VehiclePair(1,[0,7,6,9,11,14,2,4,8,1,12,15,13,10,0],[Sortie(1,4,8,[5,3])])],[])
sim=OnlineSimulator(i,c,m)
r=sim.run(s)
print(r)
assert r['success'],r['error']
assert abs(r['total_drone_energy']-406.58386782989834)<1e-6
assert abs(r['makespan']-187.65002928631299)<1e-6
assert r['service_summary']['successful']==15
assert r==sim.run(s)
print('Deterministic integration passed')
for customer in [5,3,8]:
    r=sim.run(s,{customer:False})
    print('Forced absence',customer,r)
    assert r['error'] is None,r['error']
    assert r['returned']
    assert customer in r['service_summary']['failed_customers']
    assert r['deferred_customers']==r['service_summary']['pending_customers']
assert s.vehicle_pairs[0].sorties[0].customers==[5,3]
print('ALL ONLINE INTEGRATION TESTS PASSED')

from dataclasses import replace
small=replace(i,drones=tuple(replace(d,energy_wh=300.) for d in i.drones))
short=OnlineSimulator(small,c,m).run(s)
assert short['returned'] and not short['complete'] and short['error'] is None
assert short['deferred_customers']==[3]
assert short['service_summary']['pending_customers']==[3]
print('Truncation bookkeeping passed')
