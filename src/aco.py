from time_budget import check_active_budget

import math
import random
from copy import deepcopy

from config import Config
from models import Instance, Solution, VehiclePair
from distance import DistanceMatrix
from objective import ObjectiveCalculator
from efprc import EFPRC
from clustering import CustomerClustering
from probability_adjustment import ProbabilityAwareAdjustment


class ACO:

    EPSILON = 1e-9

    def __init__(
        self,
        instance: Instance,
        config: Config,
        matrix: DistanceMatrix,
        seed=0
    ):
        self.instance = instance
        self.config = config
        self.matrix = matrix
        self.seed = seed

        self.objective = ObjectiveCalculator(
            instance, config, matrix
        )

        self.efprc = EFPRC(
            instance, config, matrix, seed=seed
        )
        self.probability_adjuster = ProbabilityAwareAdjustment(
            instance,
            config,
            matrix,
            probability_threshold=0.60
        )

        self.depot_id = instance.depot.depot_id

        self.customer_map = {
            c.customer_id: c
            for c in instance.customers
        }

        self.truck_map = {
            t.truck_id: t
            for t in instance.trucks
        }

        self.nodes = [
            self.depot_id,
            *sorted(self.customer_map)
        ]

        self.empty_weight = config.get(
            "vehicle", "drone_empty_weight"
        )

        self.horizon = config.get(
            "time", "depot_latest"
        )

        self.start_time = config.get(
            "time", "depot_earliest"
        )

        self.load_parameters()
        self.validate_parameters()
        self.reset()

    # 1. Load ACO parameters

    def load_parameters(self):

        def get(name):
            return self.config.get("aco", name)

        self.alpha = float(get("alpha_aco"))
        self.beta = float(get("beta_aco"))

        self.ant_count = int(get("ant_count"))
        self.max_iterations = int(get("max_iterations"))

        self.rcl_size = int(
            get("candidate_list_size")
        )

        self.w_dist = float(
            get("eta_weight_distance")
        )

        self.w_cap = float(
            get("eta_weight_capacity")
        )

        self.rho = float(get("evaporation_rate"))

        self.omega_g = float(
            get("global_best_weight")
        )

        self.tau_init = float(get("pheromone_init"))
        self.pheromone_q = float(get("pheromone_q"))

        self.tau_min = float(get("tau_min"))
        self.tau_max = float(get("tau_max"))

        self.no_improve_max = int(
            get("no_improve_max")
        )

        self.restart_ratio = float(
            get("stagnation_restart_ratio")
        )

        self.restart_threshold = int(
            get("stagnation_restart_threshold")
        )

    # 2. Validate parameters

    def validate_parameters(self):

        values = (
            self.alpha,
            self.beta,
            self.w_dist,
            self.w_cap,
            self.rho,
            self.omega_g,
            self.tau_init,
            self.pheromone_q,
            self.tau_min,
            self.tau_max,
            self.restart_ratio
        )

        if not all(math.isfinite(v) for v in values):
            raise ValueError("Non-finite ACO parameter")

        if self.alpha < 0 or self.beta < 0:
            raise ValueError("Invalid ACO exponents")

        if (
            self.w_dist < 0
            or self.w_cap < 0
            or self.w_dist + self.w_cap <= 0
        ):
            raise ValueError("Invalid heuristic weights")

        if not 0 < self.rho < 1:
            raise ValueError("Invalid evaporation rate")

        if not 0 < self.omega_g <= 1:
            raise ValueError("Invalid global best weight")

        if not (
            0 < self.tau_min
            <= self.tau_init
            <= self.tau_max
        ):
            raise ValueError("Invalid pheromone bounds")

        if self.pheromone_q <= 0:
            raise ValueError("Invalid pheromone quantity")

        if min(
            self.ant_count,
            self.max_iterations,
            self.rcl_size,
            self.no_improve_max,
            self.restart_threshold
        ) <= 0:
            raise ValueError("Invalid ACO integer parameter")

        if not 0 < self.restart_ratio <= 1:
            raise ValueError("Invalid restart ratio")

    # 3. Reset

    def reset(self):

        self.random = random.Random(self.seed)

        self.pheromones = {
            (i, j): self.tau_init
            for i in self.nodes
            for j in self.nodes
            if i != j
        }

        self.iteration = 0
        self.stagnation_count = 0
        self.restart_count = 0
        self.last_restart_iteration = 0
        self.history = []

        self.statistics = {
            "constructed_ants": 0,
            "successful_ants": 0,
            "fallback_count": 0,
            "relaxed_selections": 0,
            "expanded_rcl_count": 0
        }

    # 4. Pheromone lookup

    def get_pheromone(self, i, j):

        if i == j:
            raise ValueError("Self-arcs are not allowed")

        return self.pheromones[(i, j)]

    # 5. Initial truck load

    def calculate_initial_load(self, customer_ids):

        deliveries = sum(
            self.customer_map[c].weight
            for c in customer_ids
            if self.customer_map[c].is_delivery()
        )

        return deliveries + self.empty_weight

    # 6. Estimate state after visiting customer

    def estimate_customer_state(
        self,
        current_node,
        customer_id,
        current_time,
        current_load,
        truck
    ):

        customer = self.customer_map[customer_id]

        travel_time = (
            self.matrix.truck_distance(
                current_node, customer_id
            ) / truck.speed
        )

        arrival = current_time + travel_time

        departure = arrival + customer.service_time

        if customer.is_delivery():
            new_load = current_load - customer.weight
        else:
            new_load = current_load + customer.weight

        return_time = (
            departure
            + self.matrix.truck_distance(
                customer_id, self.depot_id
            ) / truck.speed
        )

        capacity_feasible = (
            -self.EPSILON
            <= new_load
            <= truck.capacity + self.EPSILON
        )

        time_feasible = (
            customer.time_window[0] - self.EPSILON
            <= arrival
            <= customer.time_window[1] + self.EPSILON
        )

        horizon_feasible = (
            return_time <= self.horizon + self.EPSILON
        )

        return {
            "customer_id": customer_id,
            "arrival": arrival,
            "departure": departure,
            "new_load": new_load,
            "return_time": return_time,
            "capacity_feasible": capacity_feasible,
            "time_feasible": time_feasible,
            "horizon_feasible": horizon_feasible,
            "feasible": (
                capacity_feasible
                and time_feasible
                and horizon_feasible
            )
        }

    # 7. Heuristic desirability - Equation 43

    def calculate_eta(
        self,
        current_node,
        customer_id,
        projected_load,
        truck_capacity
    ):

        if truck_capacity <= 0:
            raise ValueError("Invalid truck capacity")

        distance = self.matrix.truck_distance(
            current_node, customer_id
        )

        eta_dist = 1.0 / (1.0 + distance)

        eta_cap = (
            truck_capacity - projected_load
        ) / truck_capacity

        # Keep relaxed candidates numerically valid.

        eta_cap = min(1.0, max(0.0, eta_cap))

        eta = (
            self.w_dist * eta_dist
            + self.w_cap * eta_cap
        )

        return max(self.EPSILON, eta)

    # 8. Restricted Candidate List

    def build_rcl(self, current_node, remaining):

        ordered = sorted(
            remaining,
            key=lambda c: (
                self.matrix.truck_distance(
                    current_node, c
                ),
                c
            )
        )

        return ordered[:self.rcl_size]

    # 9. Three-stage candidate selection

    def build_candidate_pool(
        self,
        current_node,
        remaining,
        current_time,
        current_load,
        truck
    ):

        if not remaining:
            raise ValueError("Empty candidate pool")

        states = {
            customer_id: self.estimate_customer_state(
                current_node,
                customer_id,
                current_time,
                current_load,
                truck
            )
            for customer_id in sorted(remaining)
        }

        rcl = self.build_rcl(
            current_node, remaining
        )

        feasible_rcl = [
            c for c in rcl
            if states[c]["feasible"]
        ]

        if feasible_rcl:
            candidates = feasible_rcl
            mode = "feasible_rcl"

        else:
            feasible_all = [
                c for c in sorted(remaining)
                if states[c]["feasible"]
            ]

            if feasible_all:
                candidates = feasible_all
                mode = "expanded_rcl"

                self.statistics[
                    "expanded_rcl_count"
                ] += 1

            else:
                candidates = sorted(remaining)
                mode = "relaxed"

                self.statistics[
                    "relaxed_selections"
                ] += 1

        return {
            "candidates": candidates,
            "states": states,
            "mode": mode
        }

    # 10. Transition probabilities - Equation 44

    def calculate_probabilities(
        self,
        current_node,
        candidates,
        states,
        truck
    ):

        if not candidates:
            raise ValueError("No candidates")

        log_weights = {}

        for customer_id in candidates:

            check_active_budget()
            tau = self.get_pheromone(
                current_node, customer_id
            )

            eta = self.calculate_eta(
                current_node,
                customer_id,
                states[customer_id]["new_load"],
                truck.capacity
            )

            log_weights[customer_id] = (
                self.alpha * math.log(tau)
                + self.beta * math.log(eta)
            )

        maximum = max(log_weights.values())

        weights = {
            c: math.exp(value - maximum)
            for c, value in log_weights.items()
        }

        total = sum(weights.values())

        return {
            c: value / total
            for c, value in weights.items()
        }

    # 11. Roulette wheel selection

    def select_customer(self, probabilities):

        if not probabilities:
            raise ValueError("Empty probability distribution")

        value = self.random.random()
        cumulative = 0.0

        selected = list(probabilities)[-1]

        for customer_id, probability in (
            probabilities.items()
        ):
            check_active_budget()
            cumulative += probability

            if value < cumulative:
                selected = customer_id
                break

        return selected

    # 12. Construct a truck route

    def construct_truck_route(
        self,
        pair_id,
        customer_ids
    ):

        truck = self.truck_map[pair_id]

        remaining = set(customer_ids)

        route = [self.depot_id]

        current_node = self.depot_id
        current_time = self.start_time

        current_load = (
            self.calculate_initial_load(customer_ids)
            if remaining else 0.0
        )

        selection_history = []

        while remaining:

            check_active_budget()
            pool = self.build_candidate_pool(
                current_node,
                remaining,
                current_time,
                current_load,
                truck
            )

            probabilities = (
                self.calculate_probabilities(
                    current_node,
                    pool["candidates"],
                    pool["states"],
                    truck
                )
            )

            selected = self.select_customer(
                probabilities
            )

            state = pool["states"][selected]

            route.append(selected)
            remaining.remove(selected)

            selection_history.append({
                "from_node": current_node,
                "customer_id": selected,
                "mode": pool["mode"],
                "probability": probabilities[selected],
                "arrival": state["arrival"],
                "load": state["new_load"]
            })

            current_node = selected
            current_time = state["departure"]
            current_load = state["new_load"]

        route.append(self.depot_id)

        return {
            "pair_id": pair_id,
            "truck_route": route,
            "selection_history": selection_history
        }

    # 13. Generate customer clusters

    def create_clusters(self):

        clustering = CustomerClustering(
            self.instance,
            self.config,
            seed=self.seed
        )

        result = clustering.run()

        if not result["partition_valid"]:
            raise ValueError("Invalid customer partition")

        return result["clusters"]

    # 14. Construct complete ant solution

    def construct_ant(self, clusters=None):

        check_active_budget()
        self.statistics["constructed_ants"] += 1

        if clusters is None:
            clusters = self.create_clusters()

        self.efprc.constructor.validate_clusters(
            clusters
        )

        pairs = []
        route_history = []

        for pair_id in sorted(clusters):

            check_active_budget()
            route_result = self.construct_truck_route(
                pair_id,
                clusters[pair_id]
            )

            pairs.append(
                VehiclePair(
                    pair_id=pair_id,
                    truck_route=route_result["truck_route"],
                    sorties=[]
                )
            )

            route_history.append(route_result)

        raw_solution = Solution(
            vehicle_pairs=pairs,
            unserved_customers=[]
        )

        raw_evaluation = self.objective.evaluate(
            raw_solution
        )

        fallback_used = False

        if raw_evaluation["feasible"]:

            extraction = self.efprc.extractor.extract(
                raw_solution
            )

            candidate = extraction["solution"]

            adjusted = self.probability_adjuster.adjust(
                candidate
            )


            candidate = adjusted["solution"]

        else:

            fallback_used = True

            self.statistics["fallback_count"] += 1

            fallback = self.efprc.run()

            if not fallback["success"]:

                return {
                    "success": False,
                    "solution": fallback["solution"],
                    "raw_solution": raw_solution,
                    "fallback_used": True,
                    "cost": math.inf,
                    "route_history": route_history
                }

            candidate = fallback["solution"]

        evaluation = self.objective.evaluate(candidate)

        success = (
            evaluation["feasible"]
            and not candidate.unserved_customers
        )

        if success:
            self.statistics["successful_ants"] += 1

        return {
            "success": success,
            "solution": candidate,
            "raw_solution": raw_solution,
            "raw_cost": raw_evaluation["z_total"],
            "fallback_used": fallback_used,
            "cost": evaluation["z_total"],
            "objective": evaluation,
            "route_history": route_history
        }

    # 15. Extract directed truck arcs

    def get_truck_arcs(self, solution):

        arcs = set()

        for pair in solution.vehicle_pairs:

            check_active_budget()
            route = pair.truck_route

            for i, j in zip(route, route[1:]):

                check_active_budget()
                if i != j:
                    arcs.add((i, j))

        return arcs

    # 16. Apply MMAS bounds

    def clip_pheromone(self, value):

        return max(
            self.tau_min,
            min(self.tau_max, value)
        )

    # 17. Evaporation

    def evaporate(self):

        for arc in self.pheromones:

            check_active_budget()
            self.pheromones[arc] = (
                self.clip_pheromone(
                    (1.0 - self.rho)
                    * self.pheromones[arc]
                )
            )

    # 18. Pheromone update - Equations 45 and 46

    def update_pheromones(
        self,
        iteration_best,
        iteration_cost,
        global_best,
        global_cost
    ):

        if not (
            math.isfinite(iteration_cost)
            and math.isfinite(global_cost)
            and iteration_cost > 0
            and global_cost > 0
        ):
            raise ValueError("Invalid solution cost")

        iteration_arcs = self.get_truck_arcs(
            iteration_best
        )

        global_arcs = self.get_truck_arcs(
            global_best
        )

        iteration_deposit = (
            self.pheromone_q / iteration_cost
        )

        global_deposit = (
            self.omega_g
            * self.pheromone_q
            / global_cost
        )

        for arc, old_value in self.pheromones.items():

            check_active_budget()
            value = (1.0 - self.rho) * old_value

            if arc in iteration_arcs:
                value += iteration_deposit

            if arc in global_arcs:
                value += global_deposit

            self.pheromones[arc] = (
                self.clip_pheromone(value)
            )

        return {
            "iteration_deposit": iteration_deposit,
            "global_deposit": global_deposit,
            "iteration_arc_count": len(iteration_arcs),
            "global_arc_count": len(global_arcs)
        }

    # 19. Partial pheromone restart

    def restart_pheromones(self):

        arcs = sorted(self.pheromones)

        count = max(
            1,
            math.ceil(
                len(arcs) * self.restart_ratio
            )
        )

        selected = self.random.sample(
            arcs, count
        )

        for arc in selected:
            check_active_budget()
            self.pheromones[arc] = self.tau_init

        self.restart_count += 1

        self.last_restart_iteration = self.iteration

        return {
            "reset_arc_count": count,
            "restart_count": self.restart_count
        }

    # 20. Stagnation management

    def register_iteration(
        self,
        iteration_cost,
        previous_best_cost
    ):

        self.iteration += 1

        improved = (
            iteration_cost
            < previous_best_cost - self.EPSILON
        )

        if improved:
            self.stagnation_count = 0
        else:
            self.stagnation_count += 1

        restarted = False

        if (
            self.stagnation_count
            >= self.restart_threshold

            and self.iteration
            - self.last_restart_iteration
            >= self.restart_threshold

            and self.stagnation_count
            < self.no_improve_max
        ):

            self.restart_pheromones()
            restarted = True

        event = {
            "iteration": self.iteration,
            "improved": improved,
            "stagnation_count": self.stagnation_count,
            "restarted": restarted,
            "should_stop": (
                self.stagnation_count
                >= self.no_improve_max
            )
        }

        self.history.append(event)

        return event

    # 21. Pheromone statistics

    def get_summary(self):

        values = list(self.pheromones.values())

        return {
            "iterations": self.iteration,
            "arc_count": len(values),
            "minimum_pheromone": min(values),
            "maximum_pheromone": max(values),
            "average_pheromone": sum(values) / len(values),
            "stagnation_count": self.stagnation_count,
            "restart_count": self.restart_count,
            **self.statistics
        }

    # 22. Print ant report

    def print_report(self, result):

        print("\n" + "=" * 60)
        print("ACO ANT CONSTRUCTION REPORT")
        print("=" * 60)

        print("Success:", result["success"])
        print("Raw cost:", result.get("raw_cost"))
        print("Final cost:", result["cost"])
        print("Fallback used:", result["fallback_used"])

        for pair in result["solution"].vehicle_pairs:

            print("\nVehicle pair:", pair.pair_id)
            print("Truck route:", pair.truck_route)

            for sortie in pair.sorties:
                print("Drone sortie:", sortie.get_route())

        print("\nPHEROMONE STATISTICS")

        for name, value in self.get_summary().items():
            print(name, ":", value)

        print("=" * 60)


# ==================================================
# TESTS
# ==================================================

if __name__ == "__main__":

    from pathlib import Path
    from collections import Counter
    from dataclasses import replace

    from data_loader import load_instance, load_solution

    ROOT = Path(__file__).resolve().parent.parent

    experiment = (
        ROOT
        / "DATA"
        / "Parameter Settings"
        / "S_N100"
    )

    instance = load_instance(
        experiment / "instance_used.json"
    )

    config = Config(
        experiment / "config_used.json"
    )

    reference = load_solution(
        experiment / "solution_detail.json"
    )

    original = deepcopy(reference)

    matrix = DistanceMatrix(instance)

    aco = ACO(instance, config, matrix, seed=0)

    truck = instance.trucks[0]

    # TEST 1: Initial parameters

    print("\n--- Initial Parameters Test ---")

    assert aco.alpha == 1
    assert aco.beta == 2
    assert aco.ant_count == 5
    assert aco.rcl_size == 10
    assert aco.rho == 0.20

    print("Initial parameters passed!")

    # TEST 2: Pheromone initialization

    print("\n--- Pheromone Initialization Test ---")

    assert len(aco.pheromones) == 16 * 15

    assert all(
        value == 1.0
        for value in aco.pheromones.values()
    )

    assert all(
        i != j for i, j in aco.pheromones
    )

    print("Pheromone initialization passed!")

    # TEST 3: Directed arcs

    print("\n--- Directed Arc Test ---")

    aco.pheromones[(0, 1)] = 5.0

    assert aco.get_pheromone(0, 1) == 5.0
    assert aco.get_pheromone(1, 0) == 1.0

    aco.reset()

    print("Directed arcs passed!")

    # TEST 4: Initial truck load

    print("\n--- Initial Load Test ---")

    initial_load = aco.calculate_initial_load(
        range(1, 16)
    )

    assert abs(initial_load - 42.29) < 1e-9

    print("Initial load:", initial_load)
    print("Initial load passed!")

    # TEST 5: State calculation

    print("\n--- Customer State Test ---")

    state = aco.estimate_customer_state(
        0, 1, 0, initial_load, truck
    )

    assert abs(
        state["new_load"] - (initial_load - 2.77)
    ) < 1e-9

    assert state["feasible"]

    print("Customer state passed!")

    # TEST 6: Heuristic equation

    print("\n--- Heuristic Equation Test ---")

    eta = aco.calculate_eta(0, 1, 40, 100)

    expected = (
        1 / (1 + matrix.truck_distance(0, 1))
        + 0.85 * (100 - 40) / 100
    )

    assert abs(eta - expected) < 1e-9

    print("Heuristic equation passed!")

    # TEST 7: RCL

    print("\n--- RCL Test ---")

    rcl = aco.build_rcl(
        0, set(range(1, 16))
    )

    assert len(rcl) == 10

    distances = [
        matrix.truck_distance(0, c)
        for c in rcl
    ]

    assert distances == sorted(distances)

    print("RCL:", rcl)
    print("RCL passed!")

    # TEST 8: Candidate pool

    print("\n--- Candidate Pool Test ---")

    pool = aco.build_candidate_pool(
        0,
        set(range(1, 16)),
        0,
        initial_load,
        truck
    )

    assert pool["mode"] == "feasible_rcl"

    assert all(
        pool["states"][c]["feasible"]
        for c in pool["candidates"]
    )

    print("Candidate pool passed!")

    # TEST 9: Expanded RCL

    print("\n--- Expanded RCL Test ---")

    old_rcl_size = aco.rcl_size
    aco.rcl_size = 1

    remaining = {1, 10}

    # Customer 10 is nearer, but its pickup
    # would exceed the current truck capacity.

    expanded = aco.build_candidate_pool(
        0, remaining, 0, 99, truck
    )

    assert expanded["mode"] == "expanded_rcl"
    assert expanded["candidates"] == [1]

    aco.rcl_size = old_rcl_size

    print("Expanded RCL passed!")

    # TEST 10: Relaxed candidate selection

    print("\n--- Relaxed Selection Test ---")

    relaxed = aco.build_candidate_pool(
        0,
        {9, 10, 12},
        479,
        99,
        truck
    )

    assert relaxed["mode"] == "relaxed"

    assert set(relaxed["candidates"]) == {
        9, 10, 12
    }

    print("Relaxed selection passed!")

    # TEST 11: Probability normalization

    print("\n--- Probability Test ---")

    probabilities = aco.calculate_probabilities(
        0,
        pool["candidates"],
        pool["states"],
        truck
    )

    assert abs(
        sum(probabilities.values()) - 1
    ) < 1e-9

    assert all(
        p > 0 for p in probabilities.values()
    )

    print("Probability normalization passed!")

    # TEST 12: Pheromone influence

    print("\n--- Pheromone Influence Test ---")

    target = pool["candidates"][0]

    old_probability = probabilities[target]

    aco.pheromones[(0, target)] = 10

    updated = aco.calculate_probabilities(
        0,
        pool["candidates"],
        pool["states"],
        truck
    )

    assert updated[target] > old_probability

    aco.reset()

    print("Pheromone influence passed!")

    # TEST 13: Roulette wheel

    print("\n--- Roulette Wheel Test ---")

    selections = Counter(
        aco.select_customer({
            1: 0.8,
            2: 0.2
        })
        for _ in range(10000)
    )

    assert abs(
        selections[1] / 10000 - 0.8
    ) < 0.03

    print("Roulette wheel passed!")

    # TEST 14: Truck route construction

    print("\n--- Truck Construction Test ---")

    route_result = aco.construct_truck_route(
        1, list(range(1, 16))
    )

    route = route_result["truck_route"]

    assert route[0] == 0
    assert route[-1] == 0
    assert len(route) == 17

    assert set(route[1:-1]) == set(range(1, 16))

    print("Truck route:", route)
    print("Truck construction passed!")

    # TEST 15: Full ant construction

    print("\n--- Ant Construction Test ---")

    aco.reset()

    clusters = aco.create_clusters()

    ant = aco.construct_ant(clusters)

    assert ant["success"]

    assert ant["objective"]["feasible"]

    assert not ant["solution"].unserved_customers

    aco.print_report(ant)

    print("Ant construction passed!")

    # TEST 16: Customer conservation

    print("\n--- Customer Conservation Test ---")

    served = ant["solution"].get_served_customers()

    assert len(served) == 15

    assert set(served) == set(range(1, 16))

    print("Customer conservation passed!")

    # TEST 17: Evaporation

    print("\n--- Evaporation Test ---")

    aco.reset()
    aco.evaporate()

    assert all(
        abs(value - 0.8) < 1e-9
        for value in aco.pheromones.values()
    )

    print("Evaporation passed!")

    # TEST 18: Elite pheromone update

    print("\n--- Elite Pheromone Update Test ---")

    aco.reset()

    evaluation = aco.objective.evaluate(reference)

    cost = evaluation["z_total"]

    arcs = aco.get_truck_arcs(reference)

    aco.update_pheromones(
        reference,
        cost,
        reference,
        cost
    )

    reinforced_arc = sorted(arcs)[0]

    expected = (
        0.8
        + aco.pheromone_q / cost
        + aco.omega_g * aco.pheromone_q / cost
    )

    assert abs(
        aco.pheromones[reinforced_arc] - expected
    ) < 1e-9

    unused_arc = next(
        arc for arc in aco.pheromones
        if arc not in arcs
    )

    assert abs(
        aco.pheromones[unused_arc] - 0.8
    ) < 1e-9

    print("Elite pheromone update passed!")

    # TEST 19: MMAS bounds

    print("\n--- MMAS Bounds Test ---")

    for _ in range(100):

        aco.update_pheromones(
            reference,
            cost,
            reference,
            cost
        )

    assert all(
        aco.tau_min <= value <= aco.tau_max
        for value in aco.pheromones.values()
    )

    assert aco.clip_pheromone(100) == aco.tau_max

    assert aco.clip_pheromone(0) == aco.tau_min

    print("MMAS bounds passed!")

    # TEST 20: Partial restart

    print("\n--- Restart Test ---")

    aco.reset()

    for arc in aco.pheromones:
        aco.pheromones[arc] = 5.0

    restart = aco.restart_pheromones()

    expected_count = math.ceil(
        240 * aco.restart_ratio
    )

    assert restart["reset_arc_count"] == expected_count

    assert sum(
        value == aco.tau_init
        for value in aco.pheromones.values()
    ) == expected_count

    print("Partial restart passed!")

    # TEST 21: Stagnation and early stopping

    print("\n--- Stagnation Test ---")

    aco.reset()

    for _ in range(aco.restart_threshold):

        event = aco.register_iteration(
            iteration_cost=40,
            previous_best_cost=40
        )

    assert event["restarted"]

    assert aco.restart_count == 1

    while aco.stagnation_count < aco.no_improve_max:

        event = aco.register_iteration(
            iteration_cost=40,
            previous_best_cost=40
        )

    assert event["should_stop"]

    event = aco.register_iteration(
        iteration_cost=35,
        previous_best_cost=40
    )

    assert event["improved"]
    assert aco.stagnation_count == 0

    print("Stagnation passed!")

    # TEST 22: Ant diversity

    print("\n--- Ant Diversity Test ---")

    aco.reset()

    routes = set()

    for _ in range(5):

        result = aco.construct_truck_route(
            1, list(range(1, 16))
        )

        routes.add(
            tuple(result["truck_route"])
        )

    assert len(routes) > 1

    print("Unique routes:", len(routes))
    print("Ant diversity passed!")

    # TEST 23: Reproducibility

    print("\n--- Reproducibility Test ---")

    first = ACO(
        instance, config, matrix, seed=42
    )

    second = ACO(
        instance, config, matrix, seed=42
    )

    for _ in range(5):

        route_a = first.construct_truck_route(
            1, list(range(1, 16))
        )

        route_b = second.construct_truck_route(
            1, list(range(1, 16))
        )

        assert route_a == route_b

    print("Reproducibility passed!")

    # TEST 24: Multiple vehicle pairs

    print("\n--- Multi-Vehicle Test ---")

    multi_instance = replace(
        instance,
        vehicle_pair_count=3,
        trucks=tuple(
            replace(truck, truck_id=i)
            for i in range(1, 4)
        ),
        drones=tuple(
            replace(instance.drones[0], drone_id=i)
            for i in range(1, 4)
        )
    )

    multi_config = deepcopy(config)

    multi_config.data["etprc"]["k_cluster"] = 3

    multi_aco = ACO(
        multi_instance,
        multi_config,
        DistanceMatrix(multi_instance),
        seed=0
    )

    multi_ant = multi_aco.construct_ant()

    assert multi_ant["success"]

    assert len(
        multi_ant["solution"].vehicle_pairs
    ) == 3

    assert len(
        multi_ant["solution"].get_served_customers()
    ) == 15

    print("Multi-vehicle construction passed!")

    # TEST 25: Original solution unchanged

    print("\n--- Original Solution Test ---")

    assert reference == original

    print("Original solution unchanged!")

    # TEST 26: Reset

    print("\n--- Reset Test ---")

    aco.reset()

    assert aco.iteration == 0
    assert aco.stagnation_count == 0
    assert aco.restart_count == 0
    assert aco.history == []

    assert all(
        value == aco.tau_init
        for value in aco.pheromones.values()
    )

    print("Reset passed!")

    print("\nALL ACO TESTS PASSED!")
