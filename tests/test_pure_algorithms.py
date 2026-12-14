import argparse
from copy import deepcopy
from dataclasses import asdict
from config import Config
from data_loader import load_instance
from distance import DistanceMatrix
from efprc import EFPRC
from pure_aco import PureACO
from pure_alns import PureALNS

def test(instance_path, config_path):
    instance, config = load_instance(instance_path), Config(config_path)
    matrix = DistanceMatrix(instance)
    initial = EFPRC(instance, config, matrix, seed=0).run()
    assert initial['success']
    s0 = initial['solution']
    frozen = asdict(s0)
    for cls, budget in [(PureACO, dict(iterations=1, ant_count=1)), (PureALNS, dict(iterations=5))]:
        result = cls(instance, config, matrix, seed=0).run(initial_solution=deepcopy(s0), **budget)
        assert result['success'] and result['feasible'] and result['complete']
        assert asdict(result['initial_solution']) == frozen == asdict(s0)
        assert result['final_cost'] <= result['initial_cost'] + 1e-8
        print(result['algorithm'], result['initial_cost'], result['final_cost'])
    print('PURE ALGORITHM SMOKE TESTS PASSED')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--instance', required=True)
    p.add_argument('--config', required=True)
    a = p.parse_args()
    test(a.instance, a.config)
