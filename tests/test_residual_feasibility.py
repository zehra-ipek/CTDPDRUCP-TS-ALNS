from pathlib import Path
from copy import deepcopy
import heapq

from config import Config
from data_loader import load_instance
from distance import DistanceMatrix
from models import Solution, VehiclePair, Sortie
from online_simulator import OnlineSimulator
from residual_validation import ResidualRouteValidator
from residual_feasibility import ResidualFeasibilityEvaluator


ROOT = Path(__file__).resolve().parent.parent

experiment = (
    ROOT / "DATA" / "Parameter Settings" / "S_N100"
)

instance = load_instance(
    experiment / "instance_used.json"
)

config = Config(
    experiment / "config_used.json"
)

matrix = DistanceMatrix(instance)

solution = Solution(
    vehicle_pairs=[
        VehiclePair(
            pair_id=1,
            truck_route=[
                0, 7, 6, 9, 11, 14,
                2, 4, 8, 1, 12,
                15, 13, 10, 0
            ],
            sorties=[
                Sortie(
                    sortie_index=1,
                    launch_node=4,
                    recovery_node=8,
                    customers=[5, 3]
                )
            ]
        )
    ],
    unserved_customers=[]
)

sim = OnlineSimulator(
    instance, config, matrix, seed=0
)

sim.initialize(solution)

sim.forced = {7: False}

sim.truck_next(1, 0.0)

# Execute first customer arrival.

time, _, kind, p, data = heapq.heappop(
    sim.events
)

sim.dispatch(time, kind, p, data)

validator = ResidualRouteValidator(
    sim.routes,
    pair_id=1
)

evaluator = ResidualFeasibilityEvaluator(
    sim,
    validator,
    pair_id=1
)


print("\n--- Actual Residual Evaluation Test ---")

candidate = deepcopy(sim.routes.solution)

result = evaluator.evaluate(candidate)

print(result)

assert result["feasible"], result["violations"]

assert result["z_total"] > 0

print("Residual evaluation passed!")


print("\n--- Failed Customer Protection Test ---")

assert 7 in sim.routes.attempted_customers

assert 7 in sim.routes.failed_customers

assert 7 not in sim.routes.get_pending_customers(1)

print("Failed customer protected!")


print("\n--- Actual State Protection Test ---")

assert sim.trucks[1].current_node == 7

assert sim.routes.get_frozen_truck_route(1) == [0, 7]

assert len(sim.routes.attempted_customers) == 1

print("Actual state protected!")


print("\n--- Invalid Candidate Test ---")

candidate = deepcopy(sim.routes.solution)

candidate.vehicle_pairs[0].truck_route.remove(7)

result = evaluator.evaluate(candidate)

assert not result["feasible"]

print("Invalid candidate rejected!")


print("\n--- Local Candidate Evaluation Test ---")

candidate = deepcopy(sim.routes.solution)

route = candidate.vehicle_pairs[0].truck_route

a = route.index(13)
b = route.index(10)

route[a], route[b] = route[b], route[a]

result = evaluator.evaluate(candidate)

print(result)

assert "feasible" in result

print("Local candidate evaluated!")


print("\n--- Reproducibility Test ---")

candidate = deepcopy(sim.routes.solution)

first = evaluator.evaluate(candidate)
second = evaluator.evaluate(candidate)

assert first == second

print("Reproducibility passed!")

print("\nALL RESIDUAL FEASIBILITY TESTS PASSED!")
from fast_alns import FastALNS
from local_destroy_repair import LocalDestroyRepair


print("\n--- Local Destroy Repair Test ---")

operators = LocalDestroyRepair(
    sim.routes,
    validator,
    matrix
)

optimizer = FastALNS(
    config,
    seed=0
)

result = optimizer.optimize(
    initial_solution=deepcopy(
        sim.routes.solution
    ),
    pair_id=1,
    generate_candidate=operators.generate_candidate,
    evaluate=evaluator.evaluate,
    validate_protection=validator.is_valid,
    iterations=20
)

print("Initial cost:", result["initial_cost"])
print("Final cost:", result["final_cost"])
print("Improved:", result["improved"])
print("Statistics:", result["statistics"])
print("Runtime:", result["elapsed_time"])

assert result["success"]

assert (
    result["final_cost"]
    <= result["initial_cost"] + 1e-9
)

assert validator.is_valid(
    result["solution"]
)

assert sim.routes.get_frozen_truck_route(
    1
) == [0, 7]

assert len(
    sim.routes.attempted_customers
) == 1

print("\nOptimized truck route:")

print(
    result["solution"]
    .vehicle_pairs[0]
    .truck_route
)

print("\nLOCAL FAST ALNS TEST PASSED!")