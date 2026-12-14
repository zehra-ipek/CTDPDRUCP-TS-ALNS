from copy import deepcopy
from pathlib import Path
import argparse
from models import Customer, Truck, Drone, Depot, Instance, VehiclePair, Solution
from config import Config
from distance import DistanceMatrix
from vehicle_pair_elimination import VehiclePairElimination
from ts_alns import TSALNS

def test(config):
    customers=tuple(Customer(i,i*.1,0,'delivery',1,(0,480),10,(1.,)*8,False) for i in range(1,5))
    def fixture(cap):
        instance=Instance(Depot(0,0,0),customers,tuple(Truck(i,.5,cap) for i in (1,2)),tuple(Drone(i,1,9,12,500,1,1) for i in (1,2)),2,1.2,1.)
        return instance,DistanceMatrix(instance)
    initial=Solution([VehiclePair(1,[0,1,2,0],[]),VehiclePair(2,[0,3,4,0],[])],[])
    original=deepcopy(initial)
    instance,matrix=fixture(100)
    op=VehiclePairElimination(instance,config,matrix)
    r=op.run(initial)
    assert r['accepted'] and r['objective']['complete'] and r['objective']['feasible'],r
    assert initial==original and r['solution'].vehicle_pairs[0].truck_route==[0,0]
    assert set(r['solution'].get_served_customers())=={1,2,3,4}
    assert not op.run(r['solution'])['accepted']
    instance2,matrix2=fixture(17)
    blocked=VehiclePairElimination(instance2,config,matrix2).run(initial)
    assert not blocked['accepted'] and blocked['solution']==original,blocked
    ts=TSALNS(instance,config,matrix)
    result=ts.run(initial_solution=initial,max_iterations=1,neighborhood_size=1,alns_iterations=1,verbose=False)
    assert result['success'] and result['final_cost']<=result['initial_cost']
    assert initial==original
    print('VPE success, rollback, coverage, single-pair and TS integration tests passed')
    print('Fixture cost:',op.efprc.objective.evaluate(initial)['z_total'],'->',r['objective']['z_total'])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default=str(Path(__file__).resolve().parents[1]/'DATA/Parameter Settings/S_N100/config_used.json'))
    test(Config(parser.parse_args().config))
