from copy import deepcopy
from pathlib import Path
import argparse
from models import Customer, Truck, Drone, Depot, Instance, VehiclePair, Solution
from config import Config
from distance import DistanceMatrix
from repair_operators import RepairOperators


def test(config):
    for deterministic in (True, False):
        cfg = deepcopy(config)
        cfg.data['deterministic'] = deterministic
        customers = tuple(Customer(i, i*.15, (i%2)*.2, 'delivery', 1, (0,480), 10, (.4,.8,.6,.9,.5,.7,.8,.6), True) for i in range(1,7))
        instance = Instance(Depot(0,0,0), customers, tuple(Truck(i,.5,100) for i in (1,2)), tuple(Drone(i,1,9,12,500,1,1) for i in (1,2)),2,1.2,1.)
        partial = Solution([VehiclePair(1,[0,1,2,0],[]),VehiclePair(2,[0,3,4,0],[])],[5,6])
        original = deepcopy(partial)
        op = RepairOperators(instance,cfg,DistanceMatrix(instance))
        for name in ('R1','R2','R3'):
            result = op.repair(partial,operator=name)
            assert result['success'] and result['complete'] and result['feasible']
            assert sorted(result['solution'].get_served_customers()) == list(range(1,7))
            assert partial == original
            assert result['solution'] == op.repair(partial,operator=name)['solution']
            print(deterministic,name,result['objective']['z_total'],result['evaluation_count'])
        options = op.generate_feasible_insertions(partial,5)
        assert op.find_best_cost_insertion(partial,5) == op.sort_by_cost(options)[0]
    print('REPAIR OPTIMIZATION TESTS PASSED')

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default=str(Path(__file__).resolve().parents[1]/'DATA/Parameter Settings/S_N100/config_used.json'))
    test(Config(parser.parse_args().config))
