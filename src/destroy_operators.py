from time_budget import check_active_budget

from copy import deepcopy
import random
import math

from models import Instance, Solution
from config import Config
from distance import DistanceMatrix
from objective import ObjectiveCalculator


class DestroyOperators:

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

        self.depot_id = instance.depot.depot_id

        self.evaluation_count = 0

        self.operators = {
            "D1": self.random_removal,
            "D2": self.worst_removal,
            "D3": self.related_removal,
            "D4": self.low_probability_removal
        }

    # 1. Calculate removal count

    def get_removal_count(self, solution):

        available = len(
            self.get_removable_customers(solution)
        )

        if available == 0:
            return 0

        n = self.instance.customer_count

        q_min = max(
            3,
            math.floor(0.05 * n)
        )

        q_max = min(
            15,
            math.ceil(0.15 * n)
        )

        # Prevent invalid bounds in small instances

        q_min = min(q_min, available)

        q_max = min(
            max(q_min, q_max),
            available
        )

        return self.random.randint(
            q_min,
            q_max
        )

    # 2. Find protected launch/recovery nodes

    def get_protected_nodes(self, pair):

        protected = {self.depot_id}

        for sortie in pair.sorties:

            check_active_budget()
            protected.add(sortie.launch_node)

            protected.add(sortie.recovery_node)

        return protected

    # 3. Find removable customers

    def get_removable_customers(self, solution):

        customers = []

        for pair in solution.vehicle_pairs:

            check_active_budget()
            protected = self.get_protected_nodes(
                pair
            )

            for customer_id in pair.truck_route:

                check_active_budget()
                if customer_id not in protected:

                    customers.append(customer_id)

            for sortie in pair.sorties:

                check_active_budget()
                customers.extend(sortie.customers)

        return sorted(set(customers))

    # 4. Locate customer assignment

    def locate_customer(
        self,
        solution,
        customer_id
    ):

        if customer_id == self.depot_id:
            return None

        for pair in solution.vehicle_pairs:

            check_active_budget()
            if customer_id in pair.truck_route:

                return {
                    "pair_id": pair.pair_id,
                    "mode": "truck"
                }

            for sortie in pair.sorties:

                check_active_budget()
                if customer_id in sortie.customers:

                    return {
                        "pair_id": pair.pair_id,
                        "mode": "drone",
                        "sortie_index": (
                            sortie.sortie_index
                        )
                    }

        return None

    # 5. Remove one customer safely

    def remove_customer(
        self,
        solution,
        customer_id
    ):

        if customer_id not in (
            self.get_removable_customers(solution)
        ):

            return None

        candidate = deepcopy(solution)

        assignment = self.locate_customer(
            candidate,
            customer_id
        )

        if assignment is None:
            return None

        pair = next(

            item

            for item in candidate.vehicle_pairs

            if item.pair_id == assignment["pair_id"]
        )

        if assignment["mode"] == "truck":

            pair.truck_route.remove(
                customer_id
            )

        else:

            sortie = next(

                item

                for item in pair.sorties

                if item.sortie_index
                == assignment["sortie_index"]
            )

            sortie.customers.remove(
                customer_id
            )

            # Delete empty drone sorties

            if not sortie.customers:

                pair.sorties.remove(sortie)

        candidate.unserved_customers.append(
            customer_id
        )

        candidate.unserved_customers.sort()

        return candidate

    # 6. Remove multiple customers

    def remove_customers(
        self,
        solution,
        customer_ids
    ):

        current = deepcopy(solution)

        removed = []

        assignments = {}

        for customer_id in customer_ids:

            check_active_budget()
            assignment = self.locate_customer(
                current,
                customer_id
            )

            candidate = self.remove_customer(
                current,
                customer_id
            )

            if candidate is None:
                continue

            current = candidate

            removed.append(customer_id)

            assignments[customer_id] = assignment

        return {
            "solution": current,
            "removed_customers": removed,
            "removed_count": len(removed),
            "previous_assignments": assignments
        }

    # 7. Evaluate partial solution

    def evaluate(self, solution):

        check_active_budget()
        self.evaluation_count += 1

        return self.objective.evaluate(
            solution,
            allow_unserved=True
        )

    # 8. Normalize requested removal count

    def normalize_q(self, solution, q):

        if q is None:

            return self.get_removal_count(
                solution
            )

        if not isinstance(q, int) or q < 0:

            raise ValueError(
                "Invalid removal count"
            )

        return min(

            q,

            len(
                self.get_removable_customers(
                    solution
                )
            )
        )

    # ==============================================
    # D1: RANDOM REMOVAL
    # ==============================================

    def random_removal(
        self,
        solution,
        q=None
    ):

        q = self.normalize_q(solution, q)

        customers = self.get_removable_customers(
            solution
        )

        selected = self.random.sample(
            customers,
            q
        )

        result = self.remove_customers(
            solution,
            selected
        )

        result["operator"] = "D1"

        result["operator_name"] = "Random Removal"

        return result

    # ==============================================
    # D2: WORST REMOVAL
    # ==============================================

    def worst_removal(
        self,
        solution,
        q=None
    ):

        q = self.normalize_q(solution, q)

        current = deepcopy(solution)

        removed = []

        assignments = {}

        savings_history = []

        for iteration in range(q):

            check_active_budget()
            current_result = self.evaluate(
                current
            )

            if not current_result["feasible"]:
                break

            # Exclude unserved customer penalty
            # from marginal removal cost

            current_cost = (

                current_result["z_total"]

                - current_result["z_unserved_penalty"]
            )

            best_customer = None

            best_candidate = None

            best_saving = -math.inf

            for customer_id in (
                self.get_removable_customers(current)
            ):

                check_active_budget()
                candidate = self.remove_customer(
                    current,
                    customer_id
                )

                if candidate is None:
                    continue

                result = self.evaluate(candidate)

                if not result["feasible"]:
                    continue

                candidate_cost = (

                    result["z_total"]

                    - result["z_unserved_penalty"]
                )

                saving = (
                    current_cost - candidate_cost
                )

                if saving > best_saving:

                    best_saving = saving

                    best_customer = customer_id

                    best_candidate = candidate

            if best_customer is None:
                break

            assignments[best_customer] = (
                self.locate_customer(
                    current,
                    best_customer
                )
            )

            current = best_candidate

            removed.append(best_customer)

            savings_history.append({
                "customer_id": best_customer,
                "saving": best_saving
            })

        return {
            "solution": current,
            "removed_customers": removed,
            "removed_count": len(removed),
            "previous_assignments": assignments,
            "savings_history": savings_history,
            "operator": "D2",
            "operator_name": "Worst Removal"
        }

    # ==============================================
    # D3: RELATED REMOVAL
    # ==============================================

    def related_removal(
        self,
        solution,
        q=None
    ):

        q = self.normalize_q(solution, q)

        customers = self.get_removable_customers(
            solution
        )

        if q == 0:

            result = self.remove_customers(
                solution,
                []
            )

            result["operator"] = "D3"

            result["operator_name"] = "Related Removal"

            result["seed_customer"] = None

            return result

        seed_customer = self.random.choice(
            customers
        )

        seed = self.instance.get_customer(
            seed_customer
        )

        related = []

        for customer_id in customers:

            check_active_budget()
            if customer_id == seed_customer:
                continue

            customer = self.instance.get_customer(
                customer_id
            )

            distance = math.hypot(

                seed.x - customer.x,

                seed.y - customer.y
            )

            related.append(
                (distance, customer_id)
            )

        related.sort()

        selected = [seed_customer]

        selected.extend(

            customer_id

            for distance, customer_id
            in related[:q - 1]
        )

        result = self.remove_customers(
            solution,
            selected
        )

        result["operator"] = "D3"

        result["operator_name"] = "Related Removal"

        result["seed_customer"] = seed_customer

        return result

    # ==============================================
    # D4: LOW HOME-PROBABILITY REMOVAL
    # ==============================================

    def low_probability_removal(
        self,
        solution,
        q=None
    ):

        q = self.normalize_q(solution, q)

        if q == 0:

            result = self.remove_customers(
                solution,
                []
            )

            result["operator"] = "D4"

            result["operator_name"] = (
                "Low Probability Removal"
            )

            result["probability_history"] = []

            return result

        evaluation = self.evaluate(solution)

        if not evaluation["feasible"]:

            raise ValueError(
                "Initial solution is infeasible"
            )

        removable = set(
            self.get_removable_customers(solution)
        )

        probabilities = []

        timelines = evaluation[
            "feasibility"
        ]["timelines"]

        for pair_id, timeline in timelines.items():

            check_active_budget()
            for customer_id, arrival in (
                timeline["customer_arrivals"].items()
            ):

                check_active_budget()
                if customer_id not in removable:
                    continue

                probability = (
                    self.objective.get_presence_probability(
                        customer_id,
                        arrival
                    )
                )

                probabilities.append(
                    (probability, customer_id)
                )

        probabilities.sort()

        selected = [

            customer_id

            for probability, customer_id
            in probabilities[:q]
        ]

        result = self.remove_customers(
            solution,
            selected
        )

        result["operator"] = "D4"

        result["operator_name"] = (
            "Low Probability Removal"
        )

        result["probability_history"] = [

            {
                "customer_id": customer_id,
                "probability": probability
            }

            for probability, customer_id
            in probabilities[:q]
        ]

        return result

    # 9. Common destroy interface

    def destroy(
        self,
        solution: Solution,
        operator="D1",
        q=None
    ):

        if operator not in self.operators:

            raise ValueError(
                f"Unknown operator: {operator}"
            )

        self.evaluation_count = 0

        initial_unserved = set(
            solution.unserved_customers
        )

        result = self.operators[operator](
            solution,
            q
        )

        candidate = result["solution"]

        validation = (
            self.objective.validator
            .validate_solution(
                candidate,
                allow_unserved=True,
                fail_fast=False
            )
        )

        result["structural_feasible"] = (
            validation["structural_feasible"]
        )

        result["feasible"] = validation["feasible"]

        result["validation"] = validation

        result["evaluation_count"] = (
            self.evaluation_count
        )

        result["new_unserved_customers"] = sorted(

            set(candidate.unserved_customers)

            - initial_unserved
        )

        return result

    # 10. Print destroy report

    def print_report(self, result):

        print("\n" + "=" * 55)

        print("ALNS DESTROY OPERATOR REPORT")

        print("=" * 55)

        print("Operator:", result["operator"])

        print("Name:", result["operator_name"])

        print(
            "Removed customers:",
            result["removed_customers"]
        )

        print(
            "Removed count:",
            result["removed_count"]
        )

        print(
            "Structural feasibility:",
            result["structural_feasible"]
        )

        print(
            "Partial feasibility:",
            result["feasible"]
        )

        print(
            "Evaluations:",
            result["evaluation_count"]
        )

        print(
            "Unserved customers:",
            result["solution"].unserved_customers
        )

        print("=" * 55)


# ==================================================
# TESTS
# ==================================================

if __name__ == "__main__":

    from pathlib import Path
    from dataclasses import replace

    from data_loader import load_instance
    from efprc import EFPRC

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

    initial = efprc.run()

    assert initial["success"]

    solution = initial["solution"]

    original = deepcopy(solution)

    destroyer = DestroyOperators(
        instance,
        config,
        matrix,
        seed=0
    )

    # TEST 1: Removal count

    print("\n--- Removal Count Test ---")

    q = destroyer.get_removal_count(solution)

    assert q == 3

    print("Removal count:", q)

    print("Removal count passed!")

    # TEST 2: Protected nodes

    print("\n--- Protected Nodes Test ---")

    removable = (
        destroyer.get_removable_customers(
            solution
        )
    )

    for pair in solution.vehicle_pairs:

        protected = destroyer.get_protected_nodes(
            pair
        )

        assert not (
            set(removable) & protected
        )

    assert 0 not in removable

    print("Protected nodes passed!")

    # TEST 3: D1 Random Removal

    print("\n--- D1 Random Removal Test ---")

    d1 = destroyer.destroy(
        solution,
        operator="D1",
        q=3
    )

    destroyer.print_report(d1)

    assert d1["removed_count"] == 3

    assert d1["structural_feasible"]

    assert len(
        d1["solution"].unserved_customers
    ) == 3

    print("D1 passed!")

    # TEST 4: D2 Worst Removal

    print("\n--- D2 Worst Removal Test ---")

    d2 = destroyer.destroy(
        solution,
        operator="D2",
        q=3
    )

    destroyer.print_report(d2)

    assert d2["removed_count"] == 3

    assert d2["structural_feasible"]

    assert d2["feasible"]

    assert len(d2["savings_history"]) == 3

    print("D2 passed!")

    # TEST 5: D3 Related Removal

    print("\n--- D3 Related Removal Test ---")

    d3 = destroyer.destroy(
        solution,
        operator="D3",
        q=3
    )

    destroyer.print_report(d3)

    assert d3["removed_count"] == 3

    assert d3["structural_feasible"]

    assert d3["seed_customer"] in (
        d3["removed_customers"]
    )

    print("D3 passed!")

    # TEST 6: D4 Low Probability Removal

    print("\n--- D4 Low Probability Removal Test ---")

    d4 = destroyer.destroy(
        solution,
        operator="D4",
        q=3
    )

    destroyer.print_report(d4)

    assert d4["removed_count"] == 3

    assert d4["structural_feasible"]

    print("D4 passed!")

    # TEST 7: Stochastic probability ranking

    print("\n--- Stochastic Ranking Test ---")

    stochastic_config = deepcopy(config)

    stochastic_config.data["deterministic"] = False

    stochastic_instance = replace(

        instance,

        customers=tuple(

            replace(

                customer,

                home_probabilities=tuple(

                    0.35 + 0.03 * customer.customer_id

                    for _ in range(8)
                )
            )

            for customer in instance.customers
        )
    )

    stochastic_destroyer = DestroyOperators(
        stochastic_instance,
        stochastic_config,
        DistanceMatrix(stochastic_instance),
        seed=0
    )

    stochastic_d4 = stochastic_destroyer.destroy(
        solution,
        operator="D4",
        q=3
    )

    expected = sorted(
        removable
    )[:3]

    assert (
        stochastic_d4["removed_customers"]
        == expected
    )

    print(
        "Lowest probability customers:",
        stochastic_d4["removed_customers"]
    )

    print("Stochastic ranking passed!")

    # TEST 8: Customer conservation

    print("\n--- Customer Conservation Test ---")

    for result in (d1, d2, d3, d4):

        partial = result["solution"]

        assigned = partial.get_served_customers()

        unserved = partial.unserved_customers

        assert len(assigned) + len(unserved) == 15

        assert not (
            set(assigned) & set(unserved)
        )

        assert (
            set(assigned) | set(unserved)
            == set(range(1, 16))
        )

    print("Customer conservation passed!")

    # TEST 9: Previous assignments

    print("\n--- Previous Assignment Test ---")

    for result in (d1, d2, d3, d4):

        for customer_id in (
            result["removed_customers"]
        ):

            assert (

                result["previous_assignments"][
                    customer_id
                ]

                == destroyer.locate_customer(
                    solution,
                    customer_id
                )
            )

    print("Previous assignments passed!")

    # TEST 10: Empty sortie deletion

    print("\n--- Empty Sortie Deletion Test ---")

    from data_loader import load_solution

    reference = load_solution(
        experiment / "solution_detail.json"
    )

    pair = reference.vehicle_pairs[0]

    single_sortie = next(

        sortie

        for sortie in pair.sorties

        if len(sortie.customers) == 1
    )

    customer_id = single_sortie.customers[0]

    candidate = destroyer.remove_customer(
        reference,
        customer_id
    )

    assert candidate is not None

    assert len(
        candidate.vehicle_pairs[0].sorties
    ) == len(pair.sorties) - 1

    assert customer_id in (
        candidate.unserved_customers
    )

    print("Empty sortie deletion passed!")

    # TEST 11: Zero removal

    print("\n--- Zero Removal Test ---")

    for operator in ("D1", "D2", "D3", "D4"):

        zero = destroyer.destroy(
            solution,
            operator=operator,
            q=0
        )

        assert zero["removed_count"] == 0

        assert zero["solution"] == original

    print("Zero removal passed!")

    # TEST 12: Excessive removal count

    print("\n--- Excessive Removal Test ---")

    excessive = destroyer.destroy(
        solution,
        operator="D1",
        q=1000
    )

    assert excessive["removed_count"] == len(
        removable
    )

    assert excessive["structural_feasible"]

    print("Excessive removal passed!")

    # TEST 13: Invalid operator

    print("\n--- Invalid Operator Test ---")

    try:

        destroyer.destroy(
            solution,
            operator="D99"
        )

        raise AssertionError(
            "Invalid operator was accepted"
        )

    except ValueError:

        print("Invalid operator correctly rejected!")

    # TEST 14: Original solution unchanged

    print("\n--- Original Solution Test ---")

    assert solution == original

    assert solution.unserved_customers == []

    print("Original solution unchanged!")

    # TEST 15: Reproducibility

    print("\n--- Reproducibility Test ---")

    first = DestroyOperators(
        instance,
        config,
        matrix,
        seed=42
    )

    second = DestroyOperators(
        instance,
        config,
        matrix,
        seed=42
    )

    first_result = first.destroy(
        solution,
        operator="D1",
        q=3
    )

    second_result = second.destroy(
        solution,
        operator="D1",
        q=3
    )

    assert (

        first_result["removed_customers"]

        == second_result["removed_customers"]
    )

    print("Reproducibility passed!")

    print("\nALL DESTROY OPERATOR TESTS PASSED!")
