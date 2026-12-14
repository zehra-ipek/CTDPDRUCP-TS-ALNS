"""Paired TS-ALNS proactive plans; same seed, budget and physical instance."""
from copy import deepcopy
from time import perf_counter
from ts_alns import TSALNS
from objective import ObjectiveCalculator

def build_plans(instance, config, matrix, seed=0, **budget):
    plans = {}
    for strategy in ('A', 'B'):
        cfg = deepcopy(config)
        cfg.data['deterministic'] = strategy == 'B'
        cfg.data['disable_probability_operators'] = strategy == 'B'
        start = perf_counter()
        result = TSALNS(instance, cfg, matrix, seed=seed).run(**budget)
        elapsed = perf_counter() - start
        if not result['success']:
            raise ValueError(f'{strategy}: planning failed')
        solution = result['best_solution']
        objective = ObjectiveCalculator(instance, cfg, matrix).evaluate(solution)
        if not objective['feasible'] or not objective['complete']:
            raise ValueError(f'{strategy}: invalid plan')
        if strategy == 'B' and objective['z_fail_expected'] != 0:
            raise ValueError('B risk penalty must be zero')
        plans[strategy] = dict(solution=solution, objective=objective, offline_seconds=elapsed, seed=seed)
    return plans
