from time_budget import check_active_budget
from copy import deepcopy
import math
import time

from models import Instance, Solution, Sortie
from config import Config
from distance import DistanceMatrix
from clustering import CustomerClustering
from route_constructor import TruckRouteConstructor
from sortie_extractor import DroneSortieExtractor
from objective import ObjectiveCalculator


class EFPRC:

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

        self.clustering = CustomerClustering(
            instance,
            config,
            seed
        )

        self.constructor = TruckRouteConstructor(
            instance,
            config,
            matrix
        )

        self.extractor = DroneSortieExtractor(
            instance,
            config,
            matrix
        )

        self.objective = ObjectiveCalculator(
            instance,
            config,
            matrix
        )

        self.validator = self.objective.validator

        self.max_customers = config.get(
            "constraints",
            "max_customers_per_sortie"
        )

        self.depot_id = instance.depot.depot_id

        self.evaluation_count = 0
        self.time_budget = None

    # 1. Find vehicle pair

    def get_pair(self, solution, pair_id):

        for pair in solution.vehicle_pairs:

            check_active_budget()
            if pair.pair_id == pair_id:

                return pair

        raise KeyError(
            f"Vehicle pair {pair_id} not found"
        )

    # 2. Evaluate partial solution

    def evaluate(self, solution):

        check_active_budget()
        self.check_budget()
        self.evaluation_count += 1

        return self.objective.evaluate(
            solution,
            allow_unserved=True
        )

    # 3. Sort unserved customers by demand

    def sort_unserved_customers(self, solution):

        return sorted(

            solution.unserved_customers,

            key=lambda customer_id: (

                -self.instance.get_customer(
                    customer_id
                ).weight,

                customer_id
            )
        )

    # 4. Create truck insertion candidate

    def create_truck_candidate(
        self,
        solution,
        pair_id,
        customer_id,
        position
    ):

        return self.constructor.create_insertion_candidate(
            solution,
            pair_id,
            customer_id,
            position
        )

    # 5. Insert into an existing drone sortie

    def create_drone_candidate(
        self,
        solution,
        pair_id,
        sortie_index,
        customer_id,
        position
    ):

        if customer_id not in solution.unserved_customers:

            return None

        if not self.extractor.is_eligible(
            customer_id,
            pair_id
        ):

            return None

        candidate = deepcopy(solution)

        pair = self.get_pair(
            candidate,
            pair_id
        )

        sortie = next(

            (
                item
                for item in pair.sorties
                if item.sortie_index == sortie_index
            ),

            None
        )

        if sortie is None:

            return None

        if len(sortie.customers) >= self.max_customers:

            return None

        if not 0 <= position <= len(sortie.customers):

            return None

        sortie.customers.insert(
            position,
            customer_id
        )

        candidate.unserved_customers.remove(
            customer_id
        )

        return candidate

    # 6. Create a new drone sortie

    def create_new_sortie_candidate(
            self,
            solution,
            pair_id,
            customer_id,
            launch_index,
            recovery_index
    ):

        if customer_id not in solution.unserved_customers:
            return None

        if not self.extractor.is_eligible(
                customer_id,
                pair_id
        ):
            return None

        original_pair = self.get_pair(
            solution,
            pair_id
        )

        route = original_pair.truck_route

        if not (
                0 <= launch_index
                < recovery_index
                < len(route)
        ):
            return None

        launch_node = route[launch_index]
        recovery_node = route[recovery_index]

        if launch_node == recovery_node:
            return None

        # SAFE PRUNING 1: Drone range
        drone = self.validator.drone_map[pair_id]

        total_distance = (
                self.matrix.drone_distance(
                    launch_node,
                    customer_id
                )
                + self.matrix.drone_distance(
            customer_id,
            recovery_node
        )
        )

        if total_distance > drone.max_range_km + 1e-9:
            return None

        # Create temporary sortie without copying solution
        sortie = Sortie(
            sortie_index=(
                self.extractor.next_sortie_index(
                    original_pair
                )
            ),
            launch_node=launch_node,
            recovery_node=recovery_node,
            customers=[customer_id]
        )

        # SAFE PRUNING 2: Minimum energy requirement
        energy_result = (
            self.validator.energy.calculate_sortie_energy(
                sortie,
                drone,
                hover_time=0.0
            )
        )

        if energy_result["total_energy"] > drone.energy_wh + 1e-9:
            return None

        # Copy only after preliminary checks pass
        candidate = deepcopy(solution)

        pair = self.get_pair(
            candidate,
            pair_id
        )

        pair.sorties.append(sortie)

        candidate.unserved_customers.remove(
            customer_id
        )

        return candidate

    # 7. Generate all insertion candidates

    def generate_candidates(
        self,
        solution,
        customer_id
    ):

        check_active_budget()
        if customer_id not in solution.unserved_customers:

            return

        for pair in solution.vehicle_pairs:

            check_active_budget()
            self.check_budget()
            pair_id = pair.pair_id

            # Option A: Truck insertion

            for position in range(
                1,
                len(pair.truck_route)
            ):

                check_active_budget()
                self.check_budget()
                candidate = self.create_truck_candidate(
                    solution,
                    pair_id,
                    customer_id,
                    position
                )

                yield {
                    "solution": candidate,
                    "pair_id": pair_id,
                    "customer_id": customer_id,
                    "mode": "truck",
                    "position": position
                }

            # Check drone eligibility

            if not self.extractor.is_eligible(
                customer_id,
                pair_id
            ):

                continue

            # Option B: Existing drone sortie

            for sortie in pair.sorties:

                check_active_budget()
                self.check_budget()
                if (
                    len(sortie.customers)
                    >= self.max_customers
                ):

                    continue

                for position in range(
                    len(sortie.customers) + 1
                ):

                    check_active_budget()
                    self.check_budget()
                    candidate = (
                        self.create_drone_candidate(
                            solution,
                            pair_id,
                            sortie.sortie_index,
                            customer_id,
                            position
                        )
                    )

                    if candidate is not None:

                        yield {
                            "solution": candidate,
                            "pair_id": pair_id,
                            "customer_id": customer_id,
                            "mode": "existing_sortie",
                            "sortie_index": (
                                sortie.sortie_index
                            ),
                            "position": position
                        }

            # Option C: New drone sortie

            route = pair.truck_route

            for launch_index in range(
                len(route) - 1
            ):

                check_active_budget()
                self.check_budget()
                for recovery_index in range(
                    launch_index + 1,
                    len(route)
                ):

                    check_active_budget()
                    self.check_budget()
                    candidate = (
                        self.create_new_sortie_candidate(
                            solution,
                            pair_id,
                            customer_id,
                            launch_index,
                            recovery_index
                        )
                    )

                    if candidate is not None:

                        yield {
                            "solution": candidate,
                            "pair_id": pair_id,
                            "customer_id": customer_id,
                            "mode": "new_sortie",
                            "launch_node": (
                                route[launch_index]
                            ),
                            "recovery_node": (
                                route[recovery_index]
                            )
                        }

    # 8. Find minimum-cost feasible insertion

    def find_best_insertion(
        self,
        solution,
        customer_id
    ):

        best = None

        best_cost = math.inf

        for candidate in self.generate_candidates(
            solution,
            customer_id
        ):

            check_active_budget()
            result = self.evaluate(
                candidate["solution"]
            )

            if not result["feasible"]:

                continue

            cost = result["z_total"]

            if cost < best_cost - self.EPSILON:

                best_cost = cost

                best = {
                    **candidate,
                    "cost": cost,
                    "evaluation": result
                }

        return best

    # 9. Phase IV: Cross-cluster insertion

    def cross_cluster_insertion(
        self,
        solution
    ):

        current = deepcopy(solution)

        history = []

        customers = self.sort_unserved_customers(
            current
        )

        for customer_id in customers:

            check_active_budget()
            self.check_budget()
            best = self.find_best_insertion(
                current,
                customer_id
            )

            if best is None:

                continue

            current = best["solution"]

            history.append({

                key: value

                for key, value in best.items()

                if key not in (
                    "solution",
                    "evaluation"
                )
            })

        return {
            "solution": current,
            "inserted_count": len(history),
            "history": history,
            "remaining_customers": list(
                current.unserved_customers
            )
        }

    # 10. Remove a non-protected truck customer

    def remove_truck_customer(
        self,
        solution,
        pair_id,
        customer_id
    ):

        candidate = deepcopy(solution)

        pair = self.get_pair(
            candidate,
            pair_id
        )

        if customer_id == self.depot_id:

            return None

        if customer_id not in pair.truck_route:

            return None

        protected = self.extractor.get_protected_nodes(
            pair
        )

        if customer_id in protected:

            return None

        pair.truck_route.remove(
            customer_id
        )

        candidate.unserved_customers.append(
            customer_id
        )

        candidate.unserved_customers.sort()

        return candidate

    # 11. Repair by temporary customer removal

    def repair_customer(
        self,
        solution,
        customer_id,
        max_relocations=20
    ):

        best = self.find_best_insertion(
            solution,
            customer_id
        )

        if best is not None:

            return best

        relocation_count = 0

        best_repair = None

        best_cost = math.inf

        for pair in solution.vehicle_pairs:

            check_active_budget()
            self.check_budget()
            protected = (
                self.extractor.get_protected_nodes(pair)
            )

            movable_customers = [

                node

                for node in pair.truck_route

                if node not in protected
            ]

            for removed_id in movable_customers:

                check_active_budget()
                self.check_budget()
                if relocation_count >= max_relocations:

                    return best_repair

                relocation_count += 1

                partial = self.remove_truck_customer(
                    solution,
                    pair.pair_id,
                    removed_id
                )

                if partial is None:

                    continue

                first = self.find_best_insertion(
                    partial,
                    customer_id
                )

                if first is None:

                    continue

                second = self.find_best_insertion(
                    first["solution"],
                    removed_id
                )

                if second is None:

                    continue

                repaired = second["solution"]

                if (
                    len(repaired.unserved_customers)
                    >= len(solution.unserved_customers)
                ):

                    continue

                if second["cost"] < best_cost:

                    best_cost = second["cost"]

                    best_repair = {
                        "solution": repaired,
                        "customer_id": customer_id,
                        "relocated_customer": removed_id,
                        "mode": "relocation_repair",
                        "cost": best_cost,
                        "evaluation": second["evaluation"]
                    }

        return best_repair

    # 12. Phase V: Final repair

    def final_repair(
        self,
        solution,
        max_passes=3,
        max_relocations=20
    ):

        current = deepcopy(solution)

        history = []

        for pass_index in range(max_passes):

            check_active_budget()
            self.check_budget()
            before = len(
                current.unserved_customers
            )

            if before == 0:

                break

            customers = self.sort_unserved_customers(
                current
            )

            for customer_id in customers:

                check_active_budget()
                self.check_budget()
                repaired = self.repair_customer(
                    current,
                    customer_id,
                    max_relocations
                )

                if repaired is None:

                    continue

                current = repaired["solution"]

                history.append({

                    key: value

                    for key, value in repaired.items()

                    if key not in (
                        "solution",
                        "evaluation"
                    )
                })

            after = len(
                current.unserved_customers
            )

            if after >= before:

                break

        return {
            "solution": current,
            "history": history,
            "complete": (
                len(current.unserved_customers) == 0
            ),
            "remaining_customers": list(
                current.unserved_customers
            )
        }

    # 13. Complete EFPRC algorithm

    def check_budget(self):
        if self.time_budget is not None:
            self.time_budget.check()

    def run(self, max_repair_passes=3, max_relocations=20, time_budget=None):
        check_active_budget()
        previous_budget = self.time_budget
        self.time_budget = time_budget
        try:
            return self._run_impl(max_repair_passes, max_relocations)
        finally:
            self.time_budget = previous_budget

    def _run_impl(self, max_repair_passes=3, max_relocations=20):
        self.check_budget()
        start_time = time.perf_counter()

        self.evaluation_count = 0

        phase_times = {}

        # PHASE I
        # Customer clustering and load balancing

        self.check_budget()
        phase_start = time.perf_counter()

        self.clustering = CustomerClustering(
            self.instance,
            self.config,
            self.seed
        )

        clustering_result = self.clustering.run()

        if not clustering_result["partition_valid"]:

            raise ValueError(
                "Invalid customer partition"
            )

        phase_times["phase_1"] = (
            time.perf_counter() - phase_start
        )

        # PHASE II
        # Truck route construction

        self.check_budget()
        phase_start = time.perf_counter()

        truck_result = self.constructor.construct(
            clustering_result["clusters"],
            time_budget=self.time_budget
        )

        if not truck_result["feasible"]:

            raise ValueError(
                "Truck construction is infeasible"
            )

        phase_times["phase_2"] = (
            time.perf_counter() - phase_start
        )

        # PHASE III
        # Drone sortie extraction

        self.check_budget()
        phase_start = time.perf_counter()

        extraction_result = self.extractor.extract(
            truck_result["solution"],
            time_budget=self.time_budget
        )

        phase_times["phase_3"] = (
            time.perf_counter() - phase_start
        )

        # PHASE IV
        # Cross-cluster insertion

        self.check_budget()
        phase_start = time.perf_counter()

        cross_result = self.cross_cluster_insertion(
            extraction_result["solution"]
        )

        phase_times["phase_4"] = (
            time.perf_counter() - phase_start
        )

        # PHASE V
        # Final repair and validation

        self.check_budget()
        phase_start = time.perf_counter()

        repair_result = self.final_repair(
            cross_result["solution"],
            max_passes=max_repair_passes,
            max_relocations=max_relocations
        )

        final_solution = repair_result["solution"]

        self.check_budget()
        final_objective = self.objective.evaluate(
            final_solution,
            allow_unserved=False
        )

        complete = (
            len(final_solution.unserved_customers) == 0
        )

        success = (
            complete
            and final_objective["feasible"]
        )

        phase_times["phase_5"] = (
            time.perf_counter() - phase_start
        )

        elapsed_time = (
            time.perf_counter() - start_time
        )

        return {
            "success": success,
            "feasible": final_objective["feasible"],
            "complete": complete,
            "solution": final_solution,
            "objective": final_objective,
            "initial_truck_cost": (
                extraction_result["initial_cost"]
            ),
            "extraction_cost": (
                extraction_result["final_cost"]
            ),
            "final_cost": final_objective["z_total"],
            "unserved_customers": list(
                final_solution.unserved_customers
            ),
            "clustering": clustering_result,
            "truck_construction": truck_result,
            "extraction": extraction_result,
            "cross_insertion": cross_result,
            "repair": repair_result,
            "phase_times": phase_times,
            "elapsed_time": elapsed_time,
            "repair_evaluations": self.evaluation_count
        }

    # 14. Print final EFPRC report

    def print_report(self, result):

        print("\n" + "=" * 60)

        print("EFPRC INITIAL SOLUTION REPORT")

        print("=" * 60)

        print(
            "Phase I   - Clustering:",
            "COMPLETED"
        )

        print(
            "Phase II  - Truck construction:",
            "COMPLETED"
        )

        print(
            "Phase III - Drone extraction:",
            "COMPLETED"
        )

        print(
            "Phase IV  - Cross insertion:",
            "COMPLETED"
        )

        print(
            "Phase V   - Final repair:",
            "COMPLETED"
        )

        print("-" * 60)

        print("Success:", result["success"])

        print("Feasible:", result["feasible"])

        print("Complete:", result["complete"])

        print(
            "Unserved customers:",
            result["unserved_customers"]
        )

        print(
            f"Initial truck cost: "
            f"{result['initial_truck_cost']:.6f}"
        )

        print(
            f"After extraction:   "
            f"{result['extraction_cost']:.6f}"
        )

        print(
            f"Final objective:    "
            f"{result['final_cost']:.6f}"
        )

        print(
            f"Elapsed time: "
            f"{result['elapsed_time']:.6f} seconds"
        )

        print("\nPhase execution times:")

        for phase, duration in result[
            "phase_times"
        ].items():

            print(
                f"{phase}: {duration:.6f} seconds"
            )

        for pair in result["solution"].vehicle_pairs:

            print("\nVehicle pair:", pair.pair_id)

            print(
                "Truck route:",
                " -> ".join(
                    map(str, pair.truck_route)
                )
            )

            for sortie in pair.sorties:

                print(
                    "Drone sortie",
                    sortie.sortie_index,
                    ":",
                    " -> ".join(
                        map(str, sortie.get_route())
                    )
                )

        print("=" * 60)


# ==================================================
# TESTS
# ==================================================

if __name__ == "__main__":

    from pathlib import Path
    from dataclasses import replace

    from data_loader import load_instance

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

    matrix = DistanceMatrix(instance)

    efprc = EFPRC(
        instance,
        config,
        matrix,
        seed=0
    )

    # TEST 1: Complete EFPRC pipeline

    print("\n--- Complete EFPRC Test ---")

    result = efprc.run()

    efprc.print_report(result)

    assert result["success"] is True

    assert result["feasible"] is True

    assert result["complete"] is True

    assert result["unserved_customers"] == []

    print("Complete EFPRC passed!")

    # TEST 2: Customer coverage

    print("\n--- Customer Coverage Test ---")

    solution = result["solution"]

    assigned = solution.get_served_customers()

    assert len(assigned) == 15

    assert set(assigned) == set(range(1, 16))

    assert len(set(assigned)) == 15

    print("Customer coverage passed!")

    # TEST 3: Final objective consistency

    print("\n--- Objective Consistency Test ---")

    objective = efprc.objective.evaluate(
        solution
    )

    assert objective["feasible"]

    assert abs(
        objective["z_total"]
        - result["final_cost"]
    ) < 1e-9

    print("Objective consistency passed!")

    # TEST 4: Cross-cluster insertion

    print("\n--- Cross Insertion Test ---")

    partial = deepcopy(
        result["truck_construction"]["solution"]
    )

    partial.vehicle_pairs[0].truck_route.remove(
        7
    )

    partial.unserved_customers.append(7)

    original_partial = deepcopy(partial)

    cross = efprc.cross_cluster_insertion(
        partial
    )

    assert cross["inserted_count"] == 1

    assert cross["remaining_customers"] == []

    assert partial == original_partial

    assert efprc.validator.validate_solution(
        cross["solution"]
    )["feasible"]

    print("Cross insertion passed!")

    # TEST 5: Existing drone sortie insertion

    print("\n--- Existing Sortie Insertion Test ---")

    partial = deepcopy(
        result["truck_construction"]["solution"]
    )

    route = partial.vehicle_pairs[0].truck_route

    index = route.index(1)

    hybrid = efprc.extractor.create_candidate(
        partial,
        1,
        index,
        1
    )

    assert hybrid is not None

    hybrid.vehicle_pairs[0].truck_route.remove(15)

    hybrid.unserved_customers.append(15)

    invalid = efprc.create_drone_candidate(
        hybrid,
        1,
        0,
        15,
        0
    )

    assert invalid is None

    print("Overweight sortie insertion rejected!")

    # TEST 6: New drone sortie insertion

    print("\n--- New Sortie Insertion Test ---")

    partial = deepcopy(
        result["truck_construction"]["solution"]
    )

    partial.vehicle_pairs[0].truck_route.remove(1)

    partial.unserved_customers.append(1)

    candidate = efprc.create_new_sortie_candidate(
        partial,
        1,
        1,
        0,
        1
    )

    assert candidate is not None

    assert 1 not in candidate.unserved_customers

    assert (
        candidate.vehicle_pairs[0]
        .sorties[0].customers == [1]
    )

    print("New sortie candidate passed!")

    # TEST 7: Final repair

    print("\n--- Final Repair Test ---")

    partial = deepcopy(
        result["truck_construction"]["solution"]
    )

    partial.vehicle_pairs[0].truck_route.remove(7)

    partial.unserved_customers.append(7)

    repaired = efprc.final_repair(partial)

    assert repaired["complete"] is True

    assert repaired["remaining_customers"] == []

    assert efprc.validator.validate_solution(
        repaired["solution"]
    )["feasible"]

    print("Final repair passed!")

    # TEST 8: Multiple vehicle pairs

    print("\n--- Multiple Vehicle Pairs Test ---")

    truck = instance.trucks[0]

    drone = instance.drones[0]

    multi_instance = replace(
        instance,
        vehicle_pair_count=3,
        trucks=tuple(
            replace(truck, truck_id=i)
            for i in range(1, 4)
        ),
        drones=tuple(
            replace(drone, drone_id=i)
            for i in range(1, 4)
        )
    )

    multi_efprc = EFPRC(
        multi_instance,
        config,
        DistanceMatrix(multi_instance),
        seed=0
    )

    multi_result = multi_efprc.run()

    multi_efprc.print_report(multi_result)

    assert multi_result["success"] is True

    assert multi_result["complete"] is True

    assert len(
        multi_result["solution"].vehicle_pairs
    ) == 3

    print("Multiple vehicle pairs passed!")

    # TEST 9: Impossible instance

    print("\n--- Impossible Instance Test ---")

    impossible_instance = replace(
        instance,
        trucks=(
            replace(truck, capacity=15.0),
        )
    )

    impossible_efprc = EFPRC(
        impossible_instance,
        config,
        DistanceMatrix(impossible_instance),
        seed=0
    )

    impossible_result = impossible_efprc.run(
        max_repair_passes=1,
        max_relocations=2
    )

    assert impossible_result["success"] is False

    assert impossible_result["complete"] is False

    assert math.isinf(
        impossible_result["final_cost"]
    )

    print("Impossible instance correctly rejected!")

    # TEST 10: Reproducibility

    print("\n--- Reproducibility Test ---")

    repeated = efprc.run()

    assert repeated["solution"] == result["solution"]

    assert abs(
        repeated["final_cost"]
        - result["final_cost"]
    ) < 1e-9

    print("Reproducibility passed!")

    print("\nALL EFPRC TESTS PASSED!")
