"""Paired ACO/TS execution on a frozen scenario; plans must be optimized for that CAP."""
from copy import deepcopy
from scenario_generator import generate_profile, PROFILES
from distance import DistanceMatrix
from monte_carlo import run_trials
from stochastic_metrics import summarize

def compare(instance, config, plan_builder_a, plan_builder_b, profile, profile_seed=0, mc_seed=0, trials=100):
    scenario = generate_profile(instance, profile, profile_seed)
    cfg = deepcopy(config)
    cfg.data['deterministic'] = False
    matrix = DistanceMatrix(scenario)
    a = plan_builder_a(scenario, deepcopy(cfg), matrix)
    b = plan_builder_b(scenario, deepcopy(cfg), matrix)
    rows_a = run_trials(scenario,cfg,matrix,a,trials=trials,seed=mc_seed,reactive=True)
    rows_b = run_trials(scenario,cfg,matrix,b,trials=trials,seed=mc_seed,reactive=True)
    return dict(profile=profile, profile_seed=profile_seed, mc_seed=mc_seed, aco=rows_a, ts=rows_b, aco_summary=summarize(rows_a), ts_summary=summarize(rows_b))
