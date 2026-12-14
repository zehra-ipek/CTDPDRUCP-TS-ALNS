from time_budget import check_active_budget

from copy import deepcopy
from itertools import permutations
import random

from models import Instance, Solution
from config import Config
from distance import DistanceMatrix
from objective import ObjectiveCalculator
from efprc import EFPRC


class CrossClusterOperators:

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

        self.random = random.Random(seed)

        self.objective = ObjectiveCalculator(
            instance,
            config,
            matrix
        )

        self.efprc = EFPRC(
            instance,
            config,
            matrix,
            seed=seed
        )

        self.depot_id = instance.depot.depot_id

        self.frequency = config.get(
            "alns",
            "cross_group_frequency"
        )

        self.remove_count = config.get(
            "alns",
            "cross_group_remove_count"
        )

        if self.frequency <= 0:
            raise ValueError(
                "Invalid cross-cluster frequency"
            )

        if self.remove_count <= 0:
            raise ValueError(
                "Invalid cross-cluster removal count"
            )

        self.evaluation_count = 0

    # 1. Evaluate solution

    def evaluate(
        self,
        solution,
        allow_unserved=False
    ):

        check_active_budget()
        self.evaluation_count += 1

        return self.objective.evaluate(
            solution,
            allow_unserved=allow_unserved
        )

    # 2. Find vehicle pair

    def get_pair(self, solution, pair_id):

        for pair in solution.vehicle_pairs:

            check_active_budget()
            if pair.pair_id == pair_id:

                return pair

        raise KeyError(
            f"Vehicle pair {pair_id} not found"
        )

    # 3. Extract current customer clusters

    def get_clusters(self, solution):

        clusters = {}

        for pair in solution.vehicle_pairs:

            check_active_budget()
            customers = (

                pair.get_truck_customers()

                + pair.get_drone_customers()
            )

            clusters[pair.pair_id] = sorted(
                customers
            )

        return clusters

    # 4. Validate cluster partition

    def validate_clusters(self, clusters):

        expected = {

            customer.customer_id

            for customer in self.instance.customers
        }

        assigned = [

            customer_id

            for customers in clusters.values()

            for customer_id in customers
        ]

        expected_pairs = set(
            range(
                1,
                self.instance.vehicle_pair_count + 1
            )
        )

        return (

            set(clusters) == expected_pairs

            and len(assigned) == len(set(assigned))

            and set(assigned) == expected
        )

    # 5. Create swap cluster assignment

    def create_swap_clusters(
        self,
        clusters,
        pair_a,
        pair_b,
        customers_a,
        customers_b
    ):

        if pair_a == pair_b:
            raise ValueError(
                "Swap requires different clusters"
            )

        customers_a = list(customers_a)

        customers_b = list(customers_b)

        if not customers_a or not customers_b:

            raise ValueError(
                "Empty swap selection"
            )

        if len(customers_a) != len(customers_b):

            raise ValueError(
                "Unequal swap cardinality"
            )

        if len(set(customers_a)) != len(customers_a):

            raise ValueError(
                "Duplicate swap customers"
            )

        if len(set(customers_b)) != len(customers_b):

            raise ValueError(
                "Duplicate swap customers"
            )

        candidate = deepcopy(clusters)

        for customer_id in customers_a:

            check_active_budget()
            if customer_id not in candidate[pair_a]:

                raise ValueError(
                    "Customer not in source cluster"
                )

        for customer_id in customers_b:

            check_active_budget()
            if customer_id not in candidate[pair_b]:

                raise ValueError(
                    "Customer not in source cluster"
                )

        for customer_id in customers_a:

            check_active_budget()
            candidate[pair_a].remove(
                customer_id
            )

        for customer_id in customers_b:

            check_active_budget()
            candidate[pair_b].remove(
                customer_id
            )

        candidate[pair_a].extend(
            customers_b
        )

        candidate[pair_b].extend(
            customers_a
        )

        candidate[pair_a].sort()

        candidate[pair_b].sort()

        if not self.validate_clusters(candidate):

            raise ValueError(
                "Invalid swap partition"
            )

        return candidate

    # 6. Create transfer cluster assignment

    def create_transfer_clusters(
        self,
        clusters,
        source_pair,
        target_pair,
        customer_id
    ):

        if source_pair == target_pair:

            raise ValueError(
                "Transfer requires different clusters"
            )

        candidate = deepcopy(clusters)

        if customer_id not in candidate[source_pair]:

            raise ValueError(
                "Customer not in source cluster"
            )

        candidate[source_pair].remove(
            customer_id
        )

        candidate[target_pair].append(
            customer_id
        )

        candidate[source_pair].sort()

        candidate[target_pair].sort()

        if not self.validate_clusters(candidate):

            raise ValueError(
                "Invalid transfer partition"
            )

        return candidate

    # 7. Rebuild affected clusters

    def rebuild_clusters(
        self,
        solution,
        clusters,
        affected_pairs
    ):

        if not self.validate_clusters(clusters):

            raise ValueError(
                "Invalid customer partition"
            )

        current = deepcopy(solution)

        affected_pairs = sorted(
            set(affected_pairs)
        )

        original_clusters = self.get_clusters(
            solution
        )

        # Unaffected clusters must remain unchanged

        for pair_id in clusters:

            check_active_budget()
            if pair_id not in affected_pairs:

                if (
                    clusters[pair_id]
                    != original_clusters[pair_id]
                ):

                    raise ValueError(
                        "Unaffected cluster changed"
                    )

        # Remove affected routes and sorties

        pending = set(
            current.unserved_customers
        )

        for pair_id in affected_pairs:

            check_active_budget()
            pair = self.get_pair(
                current,
                pair_id
            )

            pending.update(
                original_clusters[pair_id]
            )

            pair.truck_route = [
                self.depot_id,
                self.depot_id
            ]

            pair.sorties = []

        current.unserved_customers = sorted(
            pending
        )

        # Reconstruct truck routes

        for pair_id in affected_pairs:

            check_active_budget()
            result = (
                self.efprc.constructor
                .construct_cluster_route(
                    current,
                    pair_id,
                    clusters[pair_id]
                )
            )

            current = result["solution"]

        # Extract drone sorties for affected pairs only

        extractor = self.efprc.extractor

        for _ in range(
            self.instance.customer_count
        ):

            check_active_budget()
            evaluation = self.evaluate(
                current,
                allow_unserved=True
            )

            if not evaluation["feasible"]:
                break

            current_cost = evaluation["z_total"]

            best_candidate = None

            best_saving = self.EPSILON

            max_span = (

                None

                if self.instance.customer_count <= 20

                else 8
            )

            for candidate, pair_id in (
                extractor.generate_advanced_candidates(
                    current,
                    max_segment_span=max_span
                )
            ):

                check_active_budget()
                if pair_id not in affected_pairs:
                    continue

                candidate_evaluation = (
                    self.evaluate(
                        candidate,
                        allow_unserved=True
                    )
                )

                if not candidate_evaluation["feasible"]:
                    continue

                saving = (

                    current_cost

                    - candidate_evaluation["z_total"]
                )

                if saving > best_saving:

                    best_saving = saving

                    best_candidate = candidate

            if best_candidate is None:
                break

            current = best_candidate

        # Reinsert skipped customers into their
        # designated clusters only

        while current.unserved_customers:

            check_active_budget()
            best = None

            pending_customers = sorted(

                current.unserved_customers,

                key=lambda customer_id: (

                    -self.instance.get_customer(
                        customer_id
                    ).weight,

                    customer_id
                )
            )

            for customer_id in pending_customers:

                check_active_budget()
                target_pair = next(

                    pair_id

                    for pair_id, customers
                    in clusters.items()

                    if customer_id in customers
                )

                if target_pair not in affected_pairs:
                    continue

                for candidate in (
                    self.efprc.generate_candidates(
                        current,
                        customer_id
                    )
                ):

                    check_active_budget()
                    if (
                        candidate["pair_id"]
                        != target_pair
                    ):

                        continue

                    evaluation = self.evaluate(
                        candidate["solution"],
                        allow_unserved=True
                    )

                    if not evaluation["feasible"]:
                        continue

                    cost = evaluation["z_total"]

                    if (
                        best is None

                        or cost < best["cost"]
                        - self.EPSILON
                    ):

                        best = {
                            "solution": (
                                candidate["solution"]
                            ),
                            "cost": cost
                        }

            if best is None:
                break

            current = best["solution"]

        complete = not current.unserved_customers

        final_evaluation = self.evaluate(
            current,
            allow_unserved=not complete
        )

        actual_clusters = self.get_clusters(
            current
        )

        assignment_preserved = (

            actual_clusters == clusters
        )

        return {
            "solution": current,
            "complete": complete,
            "feasible": final_evaluation["feasible"],
            "success": (

                complete

                and final_evaluation["feasible"]

                and assignment_preserved
            ),
            "assignment_preserved": (
                assignment_preserved
            ),
            "objective": final_evaluation,
            "affected_pairs": affected_pairs
        }

    # 8. Create rejected/no-change result

    def unchanged_result(
        self,
        solution,
        evaluation,
        operator,
        reason
    ):

        return {
            "solution": deepcopy(solution),
            "operator": operator,
            "accepted": False,
            "feasible": evaluation["feasible"],
            "old_cost": evaluation["z_total"],
            "new_cost": evaluation["z_total"],
            "saving": 0.0,
            "move": None,
            "reason": reason,
            "evaluation_count": self.evaluation_count,
            "objective": evaluation
        }

    # 9. Strict acceptance rule

    def accept_candidate(
        self,
        solution,
        initial_evaluation,
        candidate,
        operator,
        move
    ):

        if not candidate["success"]:

            return self.unchanged_result(
                solution,
                initial_evaluation,
                operator,
                "Reconstruction failed"
            )

        old_cost = initial_evaluation["z_total"]

        new_cost = candidate[
            "objective"
        ]["z_total"]

        saving = old_cost - new_cost

        if saving <= self.EPSILON:

            return self.unchanged_result(
                solution,
                initial_evaluation,
                operator,
                "No strict improvement"
            )

        return {
            "solution": candidate["solution"],
            "operator": operator,
            "accepted": True,
            "feasible": True,
            "old_cost": old_cost,
            "new_cost": new_cost,
            "saving": saving,
            "move": move,
            "reason": "Improved feasible solution",
            "evaluation_count": self.evaluation_count,
            "objective": candidate["objective"]
        }

    # ==============================================
    # C1: CROSS-CLUSTER SWAP
    # ==============================================

    def swap(
        self,
        solution,
        swap_count=None,
        attempts=3
    ):

        self.evaluation_count = 0

        initial = self.evaluate(solution)

        if not initial["feasible"]:

            raise ValueError(
                "Initial solution is infeasible"
            )

        clusters = self.get_clusters(solution)

        active_pairs = [

            pair_id

            for pair_id, customers
            in clusters.items()

            if customers
        ]

        if len(active_pairs) < 2:

            return self.unchanged_result(
                solution,
                initial,
                "C1",
                "Fewer than two active clusters"
            )

        if swap_count is None:

            swap_count = self.remove_count

        if swap_count <= 0 or attempts <= 0:

            raise ValueError(
                "Invalid swap parameters"
            )

        best = self.unchanged_result(
            solution,
            initial,
            "C1",
            "No improving swap found"
        )

        for _ in range(attempts):

            check_active_budget()
            pair_a, pair_b = self.random.sample(
                active_pairs,
                2
            )

            count = min(

                swap_count,

                len(clusters[pair_a]),

                len(clusters[pair_b])
            )

            customers_a = self.random.sample(
                clusters[pair_a],
                count
            )

            customers_b = self.random.sample(
                clusters[pair_b],
                count
            )

            new_clusters = (
                self.create_swap_clusters(
                    clusters,
                    pair_a,
                    pair_b,
                    customers_a,
                    customers_b
                )
            )

            candidate = self.rebuild_clusters(
                solution,
                new_clusters,
                [pair_a, pair_b]
            )

            move = {
                "pair_a": pair_a,
                "pair_b": pair_b,
                "customers_a": customers_a,
                "customers_b": customers_b
            }

            result = self.accept_candidate(
                solution,
                initial,
                candidate,
                "C1",
                move
            )

            if (
                result["accepted"]

                and result["saving"] > best["saving"]
            ):

                best = result

        best["evaluation_count"] = (
            self.evaluation_count
        )

        return best

    # ==============================================
    # C2: CROSS-CLUSTER TRANSFER
    # ==============================================

    def transfer(
        self,
        solution,
        max_candidates=10
    ):

        self.evaluation_count = 0

        initial = self.evaluate(solution)

        if not initial["feasible"]:

            raise ValueError(
                "Initial solution is infeasible"
            )

        clusters = self.get_clusters(solution)

        if len(clusters) < 2:

            return self.unchanged_result(
                solution,
                initial,
                "C2",
                "Fewer than two vehicle pairs"
            )

        if max_candidates is not None:

            if max_candidates <= 0:

                raise ValueError(
                    "Invalid candidate limit"
                )

        candidates = []

        # Deterministic geographical ranking

        for source_pair, target_pair in permutations(
            sorted(clusters),
            2
        ):

            check_active_budget()
            for customer_id in clusters[source_pair]:

                check_active_budget()
                source_neighbors = [

                    other_id

                    for other_id
                    in clusters[source_pair]

                    if other_id != customer_id
                ]

                target_neighbors = (
                    clusters[target_pair]
                )

                source_distance = min(

                    (

                        self.matrix.truck_distance(
                            customer_id,
                            other_id
                        )

                        for other_id in source_neighbors
                    ),

                    default=self.matrix.truck_distance(
                        customer_id,
                        self.depot_id
                    )
                )

                target_distance = min(

                    (

                        self.matrix.truck_distance(
                            customer_id,
                            other_id
                        )

                        for other_id in target_neighbors
                    ),

                    default=self.matrix.truck_distance(
                        customer_id,
                        self.depot_id
                    )
                )

                score = (

                    source_distance

                    - target_distance
                )

                candidates.append((

                    -score,

                    source_pair,

                    target_pair,

                    customer_id
                ))

        candidates.sort()

        if max_candidates is not None:

            candidates = candidates[:max_candidates]

        best = self.unchanged_result(
            solution,
            initial,
            "C2",
            "No improving transfer found"
        )

        for (
            score,
            source_pair,
            target_pair,
            customer_id
        ) in candidates:

            check_active_budget()
            new_clusters = (
                self.create_transfer_clusters(
                    clusters,
                    source_pair,
                    target_pair,
                    customer_id
                )
            )

            candidate = self.rebuild_clusters(
                solution,
                new_clusters,
                [source_pair, target_pair]
            )

            move = {
                "customer_id": customer_id,
                "source_pair": source_pair,
                "target_pair": target_pair
            }

            result = self.accept_candidate(
                solution,
                initial,
                candidate,
                "C2",
                move
            )

            if (
                result["accepted"]

                and result["saving"] > best["saving"]
            ):

                best = result

        best["evaluation_count"] = (
            self.evaluation_count
        )

        return best

    # 10. Periodic trigger

    def should_apply(self, iteration):

        return (

            iteration > 0

            and iteration % self.frequency == 0
        )

    # 11. Common interface

    def perturb(
        self,
        solution,
        iteration,
        force=False
    ):

        if not force and not self.should_apply(
            iteration
        ):

            self.evaluation_count = 0

            evaluation = self.evaluate(solution)

            result = self.unchanged_result(
                solution,
                evaluation,
                None,
                "Cross-cluster iteration not reached"
            )

            result["triggered"] = False

            return result

        operator = self.random.choice(
            ["C1", "C2"]
        )

        if operator == "C1":

            result = self.swap(solution)

        else:

            result = self.transfer(solution)

        result["triggered"] = True

        return result

    # 12. Print report

    def print_report(self, result):

        print("\n" + "=" * 55)

        print("CROSS-CLUSTER OPERATOR REPORT")

        print("=" * 55)

        print("Operator:", result["operator"])

        print("Accepted:", result["accepted"])

        print("Feasible:", result["feasible"])

        print("Reason:", result["reason"])

        print("Move:", result["move"])

        print(
            "Old cost:",
            round(result["old_cost"], 6)
        )

        print(
            "New cost:",
            round(result["new_cost"], 6)
        )

        print(
            "Saving:",
            round(result["saving"], 6)
        )

        print(
            "Evaluations:",
            result["evaluation_count"]
        )

        print("=" * 55)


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

    initial = EFPRC(
        instance,
        config,
        matrix,
        seed=0
    ).run()

    assert initial["success"]

    solution = initial["solution"]

    single_operator = CrossClusterOperators(
        instance,
        config,
        matrix,
        seed=0
    )

    # TEST 1: Single vehicle pair

    print("\n--- Single Vehicle Pair Test ---")

    single_swap = single_operator.swap(
        solution
    )

    single_transfer = single_operator.transfer(
        solution
    )

    assert not single_swap["accepted"]

    assert not single_transfer["accepted"]

    assert single_swap["solution"] == solution

    assert single_transfer["solution"] == solution

    print("Single vehicle pair passed!")

    # TEST 2: Synthetic three-pair instance

    print("\n--- Multi-Vehicle Instance Test ---")

    multi_instance = replace(

        instance,

        vehicle_pair_count=3,

        trucks=tuple(

            replace(
                instance.trucks[0],
                truck_id=pair_id
            )

            for pair_id in range(1, 4)
        ),

        drones=tuple(

            replace(
                instance.drones[0],
                drone_id=pair_id
            )

            for pair_id in range(1, 4)
        )
    )

    multi_config = deepcopy(config)

    multi_config.data["etprc"]["k_cluster"] = 3

    multi_matrix = DistanceMatrix(
        multi_instance
    )

    multi_initial = EFPRC(

        multi_instance,

        multi_config,

        multi_matrix,

        seed=0

    ).run()

    assert multi_initial["success"]

    multi_solution = multi_initial["solution"]

    original = deepcopy(multi_solution)

    operator = CrossClusterOperators(

        multi_instance,

        multi_config,

        multi_matrix,

        seed=0
    )

    print("Multi-vehicle instance passed!")

    # TEST 3: Cluster partition

    print("\n--- Cluster Partition Test ---")

    clusters = operator.get_clusters(
        multi_solution
    )

    assert len(clusters) == 3

    assert operator.validate_clusters(
        clusters
    )

    assert sum(

        len(customers)

        for customers in clusters.values()

    ) == 15

    print("Clusters:", clusters)

    print("Cluster partition passed!")

    # TEST 4: Swap assignment

    print("\n--- Swap Assignment Test ---")

    active_pairs = [

        pair_id

        for pair_id, customers
        in clusters.items()

        if customers
    ]

    assert len(active_pairs) >= 2

    pair_a, pair_b = active_pairs[:2]

    customer_a = clusters[pair_a][0]

    customer_b = clusters[pair_b][0]

    swapped = operator.create_swap_clusters(

        clusters,

        pair_a,

        pair_b,

        [customer_a],

        [customer_b]
    )

    assert customer_a in swapped[pair_b]

    assert customer_b in swapped[pair_a]

    assert customer_a not in swapped[pair_a]

    assert customer_b not in swapped[pair_b]

    assert operator.validate_clusters(swapped)

    print("Swap assignment passed!")

    # TEST 5: Transfer assignment

    print("\n--- Transfer Assignment Test ---")

    transferred = (
        operator.create_transfer_clusters(
            clusters,
            pair_a,
            pair_b,
            customer_a
        )
    )

    assert customer_a not in transferred[pair_a]

    assert customer_a in transferred[pair_b]

    assert len(transferred[pair_a]) == (

        len(clusters[pair_a]) - 1
    )

    assert len(transferred[pair_b]) == (

        len(clusters[pair_b]) + 1
    )

    assert operator.validate_clusters(
        transferred
    )

    print("Transfer assignment passed!")

    # TEST 6: Reconstruction

    print("\n--- Reconstruction Test ---")

    rebuilt = operator.rebuild_clusters(

        multi_solution,

        clusters,

        [pair_a, pair_b]
    )

    assert rebuilt["success"]

    assert rebuilt["complete"]

    assert rebuilt["feasible"]

    assert rebuilt["assignment_preserved"]

    print("Reconstruction passed!")

    # TEST 7: Unaffected cluster preservation

    print("\n--- Unaffected Cluster Test ---")

    for pair in multi_solution.vehicle_pairs:

        if pair.pair_id not in (pair_a, pair_b):

            rebuilt_pair = operator.get_pair(
                rebuilt["solution"],
                pair.pair_id
            )

            assert rebuilt_pair == pair

    print("Unaffected cluster passed!")

    # TEST 8: Full C1 swap

    print("\n--- C1 Swap Test ---")

    c1 = operator.swap(

        multi_solution,

        swap_count=1,

        attempts=3
    )

    operator.print_report(c1)

    assert c1["feasible"]

    assert c1["new_cost"] <= (

        c1["old_cost"] + 1e-9
    )

    if c1["accepted"]:

        assert c1["saving"] > 0

        assert c1["move"] is not None

    else:

        assert c1["solution"] == original

    print("C1 swap passed!")

    # TEST 9: Full C2 transfer

    print("\n--- C2 Transfer Test ---")

    c2 = operator.transfer(

        multi_solution,

        max_candidates=10
    )

    operator.print_report(c2)

    assert c2["feasible"]

    assert c2["new_cost"] <= (

        c2["old_cost"] + 1e-9
    )

    if c2["accepted"]:

        assert c2["saving"] > 0

        assert c2["move"] is not None

    else:

        assert c2["solution"] == original

    print("C2 transfer passed!")

    # TEST 10: Strict acceptance

    print("\n--- Strict Acceptance Test ---")

    evaluation = operator.evaluate(
        multi_solution
    )

    equal_candidate = {
        "solution": deepcopy(multi_solution),
        "success": True,
        "objective": evaluation
    }

    rejected = operator.accept_candidate(

        multi_solution,

        evaluation,

        equal_candidate,

        "C1",

        {}
    )

    assert not rejected["accepted"]

    assert rejected["solution"] == original

    failed_candidate = {
        "success": False
    }

    rejected_failure = operator.accept_candidate(

        multi_solution,

        evaluation,

        failed_candidate,

        "C2",

        {}
    )

    assert not rejected_failure["accepted"]

    print("Strict acceptance passed!")

    # TEST 11: Periodic trigger

    print("\n--- Periodic Trigger Test ---")

    frequency = operator.frequency

    assert not operator.should_apply(0)

    assert operator.should_apply(frequency)

    assert operator.should_apply(
        2 * frequency
    )

    if frequency > 1:

        assert not operator.should_apply(
            frequency - 1
        )

    print("Frequency:", frequency)

    print("Periodic trigger passed!")

    # TEST 12: Skip non-trigger iteration

    print("\n--- Skip Iteration Test ---")

    skipped = operator.perturb(

        multi_solution,

        iteration=0
    )

    assert not skipped["triggered"]

    assert not skipped["accepted"]

    assert skipped["solution"] == original

    print("Skip iteration passed!")

    # TEST 13: Periodic perturbation

    print("\n--- Periodic Perturbation Test ---")

    periodic = operator.perturb(

        multi_solution,

        iteration=frequency
    )

    assert periodic["triggered"]

    assert periodic["feasible"]

    assert periodic["operator"] in (
        "C1",
        "C2"
    )

    assert periodic["new_cost"] <= (

        periodic["old_cost"] + 1e-9
    )

    operator.print_report(periodic)

    print("Periodic perturbation passed!")

    # TEST 14: Customer conservation

    print("\n--- Customer Conservation Test ---")

    for result in (c1, c2, periodic):

        assigned = (

            result["solution"]

            .get_served_customers()
        )

        assert len(assigned) == 15

        assert set(assigned) == set(
            range(1, 16)
        )

        assert not result[
            "solution"
        ].unserved_customers

    print("Customer conservation passed!")

    # TEST 15: Final hard feasibility

    print("\n--- Hard Feasibility Test ---")

    for result in (c1, c2, periodic):

        validation = (

            operator.objective.validator

            .validate_solution(
                result["solution"],
                allow_unserved=False,
                fail_fast=False
            )
        )

        assert validation["feasible"]

        assert validation["violation_count"] == 0

    print("Hard feasibility passed!")

    # TEST 16: Original solution unchanged

    print("\n--- Original Solution Test ---")

    assert multi_solution == original

    assert operator.get_clusters(
        multi_solution
    ) == clusters

    print("Original solution unchanged!")

    # TEST 17: Reproducibility

    print("\n--- Reproducibility Test ---")

    first = CrossClusterOperators(

        multi_instance,

        multi_config,

        multi_matrix,

        seed=42
    )

    second = CrossClusterOperators(

        multi_instance,

        multi_config,

        multi_matrix,

        seed=42
    )

    first_result = first.swap(

        multi_solution,

        attempts=1
    )

    second_result = second.swap(

        multi_solution,

        attempts=1
    )

    assert (

        first_result["solution"]

        == second_result["solution"]
    )

    assert (

        first_result["move"]

        == second_result["move"]
    )

    print("Reproducibility passed!")

    print("\nALL CROSS-CLUSTER TESTS PASSED!")
