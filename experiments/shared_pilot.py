import argparse
import hashlib
import json
import os
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from config import Config
from data_loader import load_instance, load_solution
from distance import DistanceMatrix
from efprc import EFPRC
from aco_alns import ACOALNS
from ts_alns import TSALNS
from objective import ObjectiveCalculator


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def compare(instance_path, config_path, output, seed=0, quick=False, resume=False):
    output = Path(output)
    root = Path(__file__).resolve().parent.parent

    identity = dict(
        instance_sha256=digest(instance_path),
        config_sha256=digest(config_path),
        seed=seed,
        quick=quick,
        source_sha256={
            str(p.relative_to(root)): digest(p)
            for folder in ("src", "experiments")
            for p in sorted((root / folder).glob("*.py"))
        }
    )
    instance = load_instance(instance_path)
    config = Config(config_path)
    matrix = DistanceMatrix(instance)
    state_path = output / 'checkpoint.json'
    path = output / 'frozen_s0.json'
    if resume:
        state = json.loads(state_path.read_text())
        if state['identity'] != identity or state['s0_sha256'] != digest(path):
            raise ValueError('Checkpoint inputs or source changed')
    else:
        output.mkdir(parents=True, exist_ok=False)
        print('EFPRC started', flush=True)
        start = time.perf_counter()
        initial = EFPRC(instance, config, matrix, seed=seed).run()
        if not initial['success']:
            raise RuntimeError('EFPRC failed')
        save(path, asdict(initial['solution']))
        state = dict(identity=identity, s0_sha256=digest(path), efprc_seconds=time.perf_counter()-start, completed={})
        save(state_path, state)
    frozen = load_solution(path)
    signature = TSALNS.solution_signature(frozen)
    params = Config.ts_parameters(len(instance.customers))
    objective = ObjectiveCalculator(instance, config, matrix)
    initial_cost = objective.evaluate(frozen)['z_total']
    rows = []
    for name, cls, kwargs in [
        ('ACO-ALNS', ACOALNS, dict(aco_iterations=1 if quick else 5, ant_count=1 if quick else 5, alns_iterations=5 if quick else params['alns_iterations'])),
        ('TS-ALNS', TSALNS, dict(max_iterations=3 if quick else None, neighborhood_size=3 if quick else None, alns_iterations=5 if quick else None))]:
        solution_path = output / (name + '_solution.json')
        if name in state['completed']:
            entry = state['completed'][name]
            if digest(solution_path) != entry['sha256']:
                raise ValueError('Saved solution changed: ' + name)
            row = entry['row']
            print(name + ' restored from checkpoint', flush=True)
        else:
            print(name + ' started', flush=True)
            result = cls(instance, config, matrix, seed=seed).run(initial_solution=deepcopy(frozen), verbose=True, **kwargs)
            if TSALNS.solution_signature(result['initial_solution']) != signature or not all(result[k] for k in ('success','feasible','complete')):
                raise RuntimeError('Invalid result: ' + name)
            row = dict(algorithm=name, initial_cost=result['initial_cost'], final_cost=result['final_cost'], elapsed_seconds=result['elapsed_time'], statistics=result['statistics'])
            save(solution_path, asdict(result['solution']))
        check = objective.evaluate(load_solution(solution_path))
        if not check['feasible'] or not check['complete'] or abs(check['z_total']-row['final_cost']) > 1e-8 or abs(initial_cost-row['initial_cost']) > 1e-8:
            raise RuntimeError('Saved result failed validation: ' + name)
        state['completed'][name] = dict(row=row, sha256=digest(solution_path))
        save(state_path, state)
        rows.append(row)
        print(f"{name} completed | cost {row['final_cost']:.6f} | seconds {row['elapsed_seconds']:.2f}", flush=True)
    report = dict(instance=str(instance_path), seed=seed, quick=quick, s0_sha256=state['s0_sha256'], efprc_seconds=state['efprc_seconds'], config=config.data, results=rows)
    save(output / 'comparison.json', report)
    return report

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--instance', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--quick', action='store_true')
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    compare(a.instance, a.config, a.output, a.seed, a.quick, a.resume)
