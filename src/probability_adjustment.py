from time_budget import check_active_budget
from copy import deepcopy
from itertools import permutations

from models import Instance, Solution
from config import Config
from distance import DistanceMatrix
from objective import ObjectiveCalculator


class ProbabilityAwareAdjustment:

    EPSILON = 1e-9

    def __init__(
        self,
        instance: Instance,
        config: Config,
        matrix: DistanceMatrix,
        probability_threshold=0.60
    ):

        if not 0 <= probability_threshold <= 1:
            raise ValueError(
                "Invalid probability threshold"
            )

        self.instance = instance
        self.config = config
        self.matrix = matrix

        self.probability_threshold = (
            probability_threshold
        )

        self.objective = ObjectiveCalculator(
            instance,
            config,
            matrix
        )

        self.depot_id = instance.depot.depot_id

        self.evaluation_count = 0
        self.time_budget = None

    # 1. Evaluate solution

    def evaluate(self, solution):

        check_active_budget()
        self.check_budget()
        self.evaluation_count += 1

        return self.objective.evaluate(
            solution,
            allow_unserved=True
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

    # 3. Identify protected nodes

    def get_protected_nodes(self, pair):

        protected = {self.depot_id}

        for sortie in pair.sorties:

            check_active_budget()
            protected.add(sortie.launch_node)

            protected.add(sortie.recovery_node)

        return protected

    # 4. Calculate customer probabilities

    def get_customer_probabilities(
        self,
        evaluation
    ):

        probabilities = {}

        timelines = evaluation[
            "feasibility"
        ]["timelines"]

        for pair_id, timeline in timelines.items():

            check_active_budget()
            for customer_id, arrival in (
                timeline["customer_arrivals"].items()
            ):

                check_active_budget()
                probability = (
                    self.objective.get_presence_probability(
                        customer_id,
                        arrival
                    )
                )

                probabilities[customer_id] = {
                    "customer_id": customer_id,
                    "pair_id": pair_id,
                    "arrival_time": arrival,
                    "probability": probability,
                    "failure_probability": (
                        1 - probability
                    )
                }

        return probabilities

    # 5. Identify high-risk customers

    def get_high_risk_customers(
        self,
        evaluation
    ):

        probabilities = (
            self.get_customer_probabilities(
                evaluation
            )
        )

        high_risk = [

            item

            for item in probabilities.values()

            if item["probability"]
            < self.probability_threshold
        ]

        return sorted(

            high_risk,

            key=lambda item: (
                item["probability"],
                item["customer_id"]
            )
        )

    # 6. Locate customer assignment

    def locate_customer(
        self,
        solution,
        customer_id
    ):

        for pair in solution.vehicle_pairs:

            check_active_budget()
            if customer_id in pair.truck_route:

                return {
                    "mode": "truck",
                    "pair_id": pair.pair_id
                }

            for sortie in pair.sorties:

                check_active_budget()
                if customer_id in sortie.customers:

                    return {
                        "mode": "drone",
                        "pair_id": pair.pair_id,
                        "sortie_index": (
                            sortie.sortie_index
                        )
                    }

        return None

    # 7. Generate truck relocation candidates

    def generate_truck_candidates(
        self,
        solution,
        pair_id,
        customer_id
    ):

        pair = self.get_pair(
            solution,
            pair_id
        )

        protected = self.get_protected_nodes(
            pair
        )

        if customer_id in protected:
            return

        if customer_id not in pair.truck_route:
            return

        original_route = list(pair.truck_route)

        reduced_route = list(original_route)

        reduced_route.remove(customer_id)

        for position in range(
            1,
            len(reduced_route)
        ):

            check_active_budget()
            self.check_budget()
            new_route = list(reduced_route)

            new_route.insert(
                position,
                customer_id
            )

            if new_route == original_route:
                continue

            candidate = deepcopy(solution)

            candidate_pair = self.get_pair(
                candidate,
                pair_id
            )

            candidate_pair.truck_route = new_route

            yield {
                "solution": candidate,
                "mode": "truck_relocation",
                "pair_id": pair_id,
                "customer_id": customer_id,
                "position": position
            }

    # 8. Generate drone permutation candidates

    def generate_drone_candidates(
        self,
        solution,
        pair_id,
        sortie_index,
        customer_id
    ):

        pair = self.get_pair(
            solution,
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
            return

        if customer_id not in sortie.customers:
            return

        original_order = tuple(
            sortie.customers
        )

        for order in permutations(
            original_order
        ):

            check_active_budget()
            self.check_budget()
            if order == original_order:
                continue

            candidate = deepcopy(solution)

            candidate_pair = self.get_pair(
                candidate,
                pair_id
            )

            candidate_sortie = next(

                item

                for item in candidate_pair.sorties

                if item.sortie_index == sortie_index
            )

            candidate_sortie.customers = list(order)

            yield {
                "solution": candidate,
                "mode": "drone_permutation",
                "pair_id": pair_id,
                "sortie_index": sortie_index,
                "customer_id": customer_id,
                "new_order": list(order)
            }

    # 9. Generate candidates by assignment type

    def generate_candidates(
        self,
        solution,
        customer_id
    ):

        check_active_budget()
        assignment = self.locate_customer(
            solution,
            customer_id
        )

        if assignment is None:
            return

        pair_id = assignment["pair_id"]

        if assignment["mode"] == "truck":

            yield from self.generate_truck_candidates(
                solution,
                pair_id,
                customer_id
            )

        else:

            yield from self.generate_drone_candidates(
                solution,
                pair_id,
                assignment["sortie_index"],
                customer_id
            )

    # 10. Find best probability improvement

    def find_best_adjustment(
        self,
        solution,
        customer_id,
        current_evaluation
    ):

        probabilities = (
            self.get_customer_probabilities(
                current_evaluation
            )
        )

        if customer_id not in probabilities:
            return None

        old_probability = probabilities[
            customer_id
        ]["probability"]

        old_cost = current_evaluation["z_total"]

        best = None

        best_probability = old_probability

        best_cost = old_cost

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

            new_probabilities = (
                self.get_customer_probabilities(
                    result
                )
            )

            new_probability = new_probabilities[
                customer_id
            ]["probability"]

            new_cost = result["z_total"]

            # Target customer must improve

            if (
                new_probability
                <= old_probability + self.EPSILON
            ):
                continue

            # Total objective must not increase

            if new_cost > old_cost + self.EPSILON:
                continue

            # Total expected failures must not increase

            if (
                result["expected_failures"]
                > current_evaluation["expected_failures"]
                + self.EPSILON
            ):
                continue

            better_probability = (
                new_probability
                > best_probability + self.EPSILON
            )

            equal_probability = (
                abs(
                    new_probability
                    - best_probability
                ) <= self.EPSILON
            )

            better_cost = (
                new_cost
                < best_cost - self.EPSILON
            )

            if (
                better_probability

                or (
                    equal_probability
                    and better_cost
                )
            ):

                best_probability = new_probability

                best_cost = new_cost

                best = {
                    **candidate,
                    "old_probability": old_probability,
                    "new_probability": new_probability,
                    "old_cost": old_cost,
                    "new_cost": new_cost,
                    "evaluation": result
                }

        return best

    # 11. Main adjustment algorithm

    def check_budget(self):
        if self.time_budget is not None:
            self.time_budget.check()

    def adjust(self, solution: Solution, max_passes=3, time_budget=None):
        previous_budget = self.time_budget
        self.time_budget = time_budget
        try:
            return self._adjust_impl(solution, max_passes)
        finally:
            self.time_budget = previous_budget

    def _adjust_impl(self, solution: Solution, max_passes=3):
        self.check_budget()
        if max_passes < 0:
            raise ValueError(
                "Negative pass limit"
            )

        self.evaluation_count = 0

        current = deepcopy(solution)

        initial = self.evaluate(current)

        if not initial["feasible"]:

            raise ValueError(
                "Initial solution is infeasible"
            )

        current_evaluation = initial

        initial_risk = (
            self.get_high_risk_customers(
                initial
            )
        )

        history = []

        for pass_index in range(max_passes):

            check_active_budget()
            self.check_budget()
            high_risk = (
                self.get_high_risk_customers(
                    current_evaluation
                )
            )

            if not high_risk:
                break

            improved = False

            for item in high_risk:

                check_active_budget()
                self.check_budget()
                customer_id = item["customer_id"]

                current_probabilities = (
                    self.get_customer_probabilities(
                        current_evaluation
                    )
                )

                probability = current_probabilities[
                    customer_id
                ]["probability"]

                if probability >= self.probability_threshold:
                    continue

                best = self.find_best_adjustment(
                    current,
                    customer_id,
                    current_evaluation
                )

                if best is None:
                    continue

                current = best["solution"]

                current_evaluation = best["evaluation"]

                history.append({

                    key: value

                    for key, value in best.items()

                    if key not in (
                        "solution",
                        "evaluation"
                    )
                })

                improved = True

            if not improved:
                break

        final_risk = (
            self.get_high_risk_customers(
                current_evaluation
            )
        )

        return {
            "solution": current,
            "feasible": current_evaluation["feasible"],
            "complete": current_evaluation["complete"],
            "initial_cost": initial["z_total"],
            "final_cost": current_evaluation["z_total"],
            "initial_expected_failures": (
                initial["expected_failures"]
            ),
            "final_expected_failures": (
                current_evaluation["expected_failures"]
            ),
            "initial_high_risk_count": len(initial_risk),
            "final_high_risk_count": len(final_risk),
            "remaining_high_risk_customers": final_risk,
            "adjustment_count": len(history),
            "history": history,
            "evaluation_count": self.evaluation_count,
            "objective": current_evaluation
        }

    # 12. Print report

    def print_report(self, result):

        print("\n" + "=" * 55)

        print("PROBABILITY-AWARE ADJUSTMENT REPORT")

        print("=" * 55)

        print("Feasible:", result["feasible"])

        print("Complete:", result["complete"])

        print(
            "Probability threshold:",
            self.probability_threshold
        )

        print(
            "Initial high-risk customers:",
            result["initial_high_risk_count"]
        )

        print(
            "Final high-risk customers:",
            result["final_high_risk_count"]
        )

        print(
            "Initial expected failures:",
            result["initial_expected_failures"]
        )

        print(
            "Final expected failures:",
            result["final_expected_failures"]
        )

        print(
            f"Initial cost: "
            f"{result['initial_cost']:.6f}"
        )

        print(
            f"Final cost: "
            f"{result['final_cost']:.6f}"
        )

        print(
            "Accepted adjustments:",
            result["adjustment_count"]
        )

        print(
            "Candidate evaluations:",
            result["evaluation_count"]
        )

        for event in result["history"]:

            print(
                "Customer:", event["customer_id"],
                "| Mode:", event["mode"],
                "| Probability:",
                round(event["old_probability"], 4),
                "->",
                round(event["new_probability"], 4)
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

    adjuster = ProbabilityAwareAdjustment(
        instance,
        config,
        matrix
    )

    # TEST 1: Deterministic probabilities

    print("\n--- Deterministic Probability Test ---")

    evaluation = adjuster.evaluate(solution)

    probabilities = (
        adjuster.get_customer_probabilities(
            evaluation
        )
    )

    assert len(probabilities) == 15

    assert all(

        item["probability"] == 1.0

        for item in probabilities.values()
    )

    print("Deterministic probability passed!")

    # TEST 2: No deterministic high-risk customers

    print("\n--- Deterministic Risk Test ---")

    risk = adjuster.get_high_risk_customers(
        evaluation
    )

    assert risk == []

    print("Deterministic risk passed!")

    # TEST 3: Deterministic adjustment

    print("\n--- Deterministic Adjustment Test ---")

    result = adjuster.adjust(solution)

    assert result["feasible"]

    assert result["complete"]

    assert result["adjustment_count"] == 0

    assert result["solution"] == original

    print("Deterministic adjustment passed!")

    # TEST 4: Create stochastic test instance

    print("\n--- Stochastic Instance Test ---")

    stochastic_config = deepcopy(config)

    stochastic_config.data["deterministic"] = False

    stochastic_instance = replace(

        instance,

        customers=tuple(

            replace(

                customer,

                home_probabilities=(
                    0.35,
                    0.45,
                    0.95,
                    0.90,
                    0.80,
                    0.70,
                    0.60,
                    0.50
                )
            )

            for customer in instance.customers
        )
    )

    stochastic_adjuster = ProbabilityAwareAdjustment(
        stochastic_instance,
        stochastic_config,
        DistanceMatrix(stochastic_instance),
        probability_threshold=0.60
    )

    stochastic_evaluation = (
        stochastic_adjuster.evaluate(solution)
    )

    assert stochastic_evaluation["feasible"]

    assert (
        stochastic_evaluation["expected_failures"] > 0
    )

    print("Stochastic instance passed!")

    # TEST 5: High-risk detection

    print("\n--- High-Risk Detection Test ---")

    risk = (
        stochastic_adjuster.get_high_risk_customers(
            stochastic_evaluation
        )
    )

    assert len(risk) > 0

    assert all(

        item["probability"] < 0.60

        for item in risk
    )

    print("High-risk customers:", len(risk))

    print("High-risk detection passed!")

    # TEST 6: Customer assignment

    print("\n--- Customer Assignment Test ---")

    for customer in instance.customers:

        assignment = (
            stochastic_adjuster.locate_customer(
                solution,
                customer.customer_id
            )
        )

        assert assignment is not None

        assert assignment["mode"] in (
            "truck",
            "drone"
        )

    print("Customer assignment passed!")

    # TEST 7: Protected nodes

    print("\n--- Protected Nodes Test ---")

    for pair in solution.vehicle_pairs:

        protected = (
            stochastic_adjuster.get_protected_nodes(
                pair
            )
        )

        for sortie in pair.sorties:

            assert sortie.launch_node in protected

            assert sortie.recovery_node in protected

    print("Protected nodes passed!")

    # TEST 8: Full stochastic adjustment

    print("\n--- Full Stochastic Adjustment Test ---")

    stochastic_result = (
        stochastic_adjuster.adjust(solution)
    )

    stochastic_adjuster.print_report(
        stochastic_result
    )

    assert stochastic_result["feasible"]

    assert stochastic_result["complete"]

    assert (
        stochastic_result["final_cost"]
        <= stochastic_result["initial_cost"] + 1e-9
    )

    assert (
        stochastic_result["final_expected_failures"]
        <= stochastic_result["initial_expected_failures"]
        + 1e-9
    )

    print("Full stochastic adjustment passed!")

    # TEST 9: Accepted moves

    print("\n--- Accepted Moves Test ---")

    for event in stochastic_result["history"]:

        assert (
            event["new_probability"]
            > event["old_probability"]
        )

        assert (
            event["new_cost"]
            <= event["old_cost"] + 1e-9
        )

    print("Accepted moves passed!")

    # TEST 10: Original solution unchanged

    print("\n--- Original Solution Test ---")

    assert solution == original

    print("Original solution unchanged!")

    # TEST 11: Customer coverage

    print("\n--- Customer Coverage Test ---")

    assigned = (
        stochastic_result["solution"]
        .get_served_customers()
    )

    assert len(assigned) == 15

    assert set(assigned) == set(range(1, 16))

    print("Customer coverage passed!")

    # TEST 12: Final feasibility

    print("\n--- Final Feasibility Test ---")

    validation = (
        stochastic_adjuster.objective.validator
        .validate_solution(
            stochastic_result["solution"],
            allow_unserved=False
        )
    )

    assert validation["feasible"]

    assert validation["violation_count"] == 0

    print("Final feasibility passed!")

    print(
        "\nALL PROBABILITY ADJUSTMENT TESTS PASSED!"
    )
