"""Paired online simulation; incomplete runs are retained, not silently dropped."""
from copy import deepcopy
from time import perf_counter
from online_simulator import OnlineSimulator
from objective import ObjectiveCalculator
from scenario_generator import customer_uniform

class ScenarioSimulator(OnlineSimulator):
    def __init__(self, instance, config, matrix, seed, trial):
        super().__init__(instance, config, matrix, seed)
        self.trial = trial

    def service(self, p, node, time, vehicle):
        # Residual forecasts explicitly force future success. Respect those
        # overrides and never reveal future random outcomes to the optimizer.
        if node not in self.forced:
            probability = self.execution.get_presence_probability(node, time)
            self.forced[node] = customer_uniform(self.seed, self.trial, node) <= probability
        return super().service(p, node, time, vehicle)

def run_trials(instance, config, matrix, solution, trials=100, seed=0, reactive=False):
    if trials < 1:
        raise ValueError('trials must be positive')
    config = deepcopy(config)
    config.data['deterministic'] = False
    objective = ObjectiveCalculator(instance, config, matrix)
    fixed = objective.calculate_fixed_cost(solution)
    rows = []
    for trial in range(trials):
        start = perf_counter()
        result = ScenarioSimulator(instance, config, matrix, seed, trial).run(deepcopy(solution), reactive=reactive)
        elapsed = perf_counter() - start
        service = result['service_summary']
        recourse = sum(objective.calculate_recourse_cost(c) for c in service['failed_customers'])
        truck = result['total_truck_distance'] * config.get('cost','truck_cost_per_km')
        drone = result['total_drone_energy'] * config.get('cost','drone_energy_cost_per_wh')
        rows.append(dict(trial=trial, seed=seed, reactive=reactive, success=result['success'], error=result['error'], attempted=service['attempted'], failed=service['failed'], pending=service['pending'], fixed_cost=fixed, truck_cost=truck, drone_cost=drone, recourse_cost=recourse, total_cost=fixed+truck+drone+recourse if result['success'] else None, elapsed_seconds=elapsed, online_seconds=sum(r['elapsed_time'] for r in result['replans']), replans=len(result['replans']), makespan=result['makespan']))
    return rows
