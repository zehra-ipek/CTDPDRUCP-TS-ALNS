from time_budget import check_active_budget

from copy import deepcopy
import math
import random

from models import Instance, Solution
from config import Config
from distance import DistanceMatrix
from objective import ObjectiveCalculator
from efprc import EFPRC


class RepairOperators:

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

        # E2: Diversified Repair configuration
        self.rng = random.Random(seed)
        self.diversified_repair = False
        self.rcl_size = 3

        # E4: Hybrid Adaptive Repair configuration
        self.hybrid_repair = False
        self.greedy_probability = 0.30

        self.hybrid_rng = random.Random(seed)

        self.hybrid_statistics = {
            "greedy": 0,
            "diversified": 0
        }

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

        self.evaluation_count = 0

        self.operators = {
            "R1": self.greedy_insertion,
            "R2": self.regret_insertion,
            "R3": self.timeslot_aware_insertion
        }

    # 1. Evaluate candidate

    def evaluate(
            self,
            solution,
            allow_unserved=True,
            fail_fast=False
    ):

        check_active_budget()
        self.evaluation_count += 1

        return self.objective.evaluate(
            solution,
            allow_unserved=allow_unserved,
            fail_fast=fail_fast
        )

    # 2. Get objective without unserved penalty

    def get_routing_cost(self, evaluation):

        if not evaluation["feasible"]:
            return math.inf

        return (
            evaluation["z_total"]
            - evaluation["z_unserved_penalty"]
        )

    # 3. Find customer arrival time

    def get_customer_arrival(
        self,
        evaluation,
        customer_id
    ):

        timelines = evaluation[
            "feasibility"
        ]["timelines"]

        for pair_id, timeline in timelines.items():

            check_active_budget()
            arrivals = timeline["customer_arrivals"]

            if customer_id in arrivals:

                return arrivals[customer_id]

        raise KeyError(
            f"Arrival time missing for {customer_id}"
        )

    # 4. Find customer presence probability

    def get_customer_probability(
        self,
        evaluation,
        customer_id
    ):

        arrival = self.get_customer_arrival(
            evaluation,
            customer_id
        )

        return self.objective.get_presence_probability(
            customer_id,
            arrival
        )

    # 5. Generate feasible insertion options

    def generate_feasible_insertions(
        self,
        solution,
        customer_id
    ):

        if customer_id not in (
            solution.unserved_customers
        ):

            return []

        options = []

        for candidate in (
            self.efprc.generate_candidates(
                solution,
                customer_id
            )
        ):

            check_active_budget()
            candidate_solution = candidate["solution"]

            evaluation = self.evaluate(
                candidate_solution,
                fail_fast=True
            )

            if not evaluation["feasible"]:
                continue

            arrival = self.get_customer_arrival(
                evaluation,
                customer_id
            )
            probability = self.objective.get_presence_probability(
                customer_id, arrival
            )

            options.append({

                **candidate,

                "customer_id": customer_id,

                "cost": self.get_routing_cost(
                    evaluation
                ),

                "probability": probability,

                "arrival_time": arrival,

                "evaluation": evaluation
            })

        return options

    # 6. Sort insertion options by cost

    def sort_by_cost(self, options):

        return sorted(

            options,

            key=lambda option: (

                option["cost"],

                -option["probability"],

                option["customer_id"]
            )
        )
    # E2: Restricted Candidate List selection

    def select_rcl_candidate(self, ordered_options):

        if not ordered_options:
            return None

        # E4: Hybrid repair
        if self.hybrid_repair:

            if self.hybrid_rng.random() < self.greedy_probability:
                self.hybrid_statistics["greedy"] += 1

                return ordered_options[0]

            self.hybrid_statistics["diversified"] += 1

        # E1: Standard repair
        elif not self.diversified_repair:

            return ordered_options[0]

        # E2 / E3 / E4: Restricted Candidate List
        limit = min(
            self.rcl_size,
            len(ordered_options)
        )

        rcl = ordered_options[:limit]

        return self.rng.choice(rcl)

    def update_hybrid_probability(self, stagnation):

        if stagnation < 4:

            self.greedy_probability = 0.30

        elif stagnation < 8:

            self.greedy_probability = 0.15

        else:

            self.greedy_probability = 0.05

        return self.greedy_probability

    # 7. Find best cost insertion

    def find_best_cost_insertion(
        self,
        solution,
        customer_id
    ):

        options = self.generate_feasible_insertions(
            solution,
            customer_id
        )

        if not options:
            return None

        ordered = self.sort_by_cost(options)

        return self.select_rcl_candidate(ordered)

    # 8. Find best probability insertion

    def find_best_probability_insertion(
        self,
        solution,
        customer_id
    ):

        options = self.generate_feasible_insertions(
            solution,
            customer_id
        )

        if not options:
            return None

        ordered = sorted(
            options,
            key=lambda option: (
                -option["probability"],
                option["cost"]
            )
        )

        return self.select_rcl_candidate(ordered)

    # 9. Calculate regret value

    def calculate_regret(self, options):

        if not options:
            return None

        ordered = self.sort_by_cost(options)

        if len(ordered) == 1:

            # Only one feasible opportunity

            return math.inf

        return (
            ordered[1]["cost"]
            - ordered[0]["cost"]
        )

    # 10. Create insertion history entry

    def create_history_entry(
        self,
        candidate
    ):

        return {

            key: value

            for key, value in candidate.items()

            if key not in (
                "solution",
                "evaluation"
            )
        }

    # ==============================================
    # R1: GREEDY INSERTION
    # ==============================================

    def greedy_insertion(self, solution):

        current = deepcopy(solution)

        history = []

        while current.unserved_customers:

            check_active_budget()
            best = None

            for customer_id in sorted(
                current.unserved_customers
            ):

                check_active_budget()
                candidate = (
                    self.find_best_cost_insertion(
                        current,
                        customer_id
                    )
                )

                if candidate is None:
                    continue

                if best is None:

                    best = candidate

                elif (
                    candidate["cost"]
                    < best["cost"] - self.EPSILON
                ):

                    best = candidate

            if best is None:
                break

            current = best["solution"]

            history.append(
                self.create_history_entry(best)
            )

        return {
            "solution": current,
            "history": history,
            "operator": "R1",
            "operator_name": "Greedy Insertion"
        }

    # ==============================================
    # R2: REGRET-2 INSERTION
    # ==============================================

    def regret_insertion(self, solution):

        current = deepcopy(solution)

        history = []

        while current.unserved_customers:

            check_active_budget()
            best = None

            best_regret = -math.inf

            for customer_id in sorted(
                current.unserved_customers
            ):

                check_active_budget()
                options = (
                    self.generate_feasible_insertions(
                        current,
                        customer_id
                    )
                )

                if not options:
                    continue

                ordered = self.sort_by_cost(
                    options
                )

                regret = (math.inf if len(ordered) == 1 else
                          ordered[1]["cost"] - ordered[0]["cost"])

                selected = self.select_rcl_candidate(ordered)

                candidate = {
                    **selected,
                    "regret": regret,
                    "option_count": len(ordered)
                }

                if best is None:

                    best = candidate

                    best_regret = regret

                elif regret > best_regret:

                    best = candidate

                    best_regret = regret

                elif regret == best_regret:

                    if (
                        candidate["cost"]
                        < best["cost"]
                    ):

                        best = candidate

                        best_regret = regret

            if best is None:
                break

            current = best["solution"]

            history.append(
                self.create_history_entry(best)
            )

        return {
            "solution": current,
            "history": history,
            "operator": "R2",
            "operator_name": "Regret-2 Insertion"
        }

    # ==============================================
    # R3: TIMESLOT-AWARE INSERTION
    # ==============================================

    def timeslot_aware_insertion(
        self,
        solution
    ):

        current = deepcopy(solution)

        history = []

        while current.unserved_customers:

            check_active_budget()
            best = None

            for customer_id in sorted(
                current.unserved_customers
            ):

                check_active_budget()
                candidate = (
                    self.find_best_probability_insertion(
                        current,
                        customer_id
                    )
                )

                if candidate is None:
                    continue

                if best is None:

                    best = candidate

                    continue

                better_probability = (

                    candidate["probability"]

                    > best["probability"]
                    + self.EPSILON
                )

                equal_probability = (

                    abs(

                        candidate["probability"]

                        - best["probability"]

                    ) <= self.EPSILON
                )

                better_cost = (

                    candidate["cost"]

                    < best["cost"] - self.EPSILON
                )

                if (

                    better_probability

                    or (

                        equal_probability

                        and better_cost
                    )
                ):

                    best = candidate

            if best is None:
                break

            current = best["solution"]

            history.append(
                self.create_history_entry(best)
            )

        return {
            "solution": current,
            "history": history,
            "operator": "R3",
            "operator_name": "Timeslot-Aware Insertion"
        }

    # 11. Common repair interface

    def repair(
        self,
        solution: Solution,
        operator="R1",
        use_fallback=True
    ):

        if operator not in self.operators:

            raise ValueError(
                f"Unknown repair operator: {operator}"
            )

        self.evaluation_count = 0

        initial_unserved = set(
            solution.unserved_customers
        )

        initial_validation = (
            self.objective.validator
            .validate_solution(
                solution,
                allow_unserved=True,
                fail_fast=False
            )
        )

        if not initial_validation[
            "structural_feasible"
        ]:

            raise ValueError(
                "Structurally invalid repair input"
            )

        result = self.operators[operator](
            solution
        )

        current = result["solution"]

        fallback_used = False

        fallback_history = []

        fallback_evaluations = 0

        # EFPRC fallback repair

        if (
            current.unserved_customers
            and use_fallback
        ):

            fallback_used = True

            previous_count = (
                self.efprc.evaluation_count
            )

            fallback = self.efprc.final_repair(
                current,
                max_passes=3,
                max_relocations=20
            )

            current = fallback["solution"]

            fallback_history = fallback["history"]

            fallback_evaluations = (
                self.efprc.evaluation_count
                - previous_count
            )

        complete = (
            len(current.unserved_customers) == 0
        )

        final_evaluation = self.evaluate(
            current,
            allow_unserved=not complete
        )

        remaining = sorted(
            current.unserved_customers
        )

        inserted = sorted(

            initial_unserved

            - set(remaining)
        )

        return {

            **result,

            "solution": current,

            "success": (
                complete
                and final_evaluation["feasible"]
            ),

            "complete": complete,

            "feasible": final_evaluation["feasible"],

            "inserted_customers": inserted,

            "inserted_count": len(inserted),

            "remaining_customers": remaining,

            "fallback_used": fallback_used,

            "fallback_history": fallback_history,

            "evaluation_count": (
                self.evaluation_count
                + fallback_evaluations
            ),

            "objective": final_evaluation
        }

    # 12. Print report

    def print_report(self, result):

        print("\n" + "=" * 55)

        print("ALNS REPAIR OPERATOR REPORT")

        print("=" * 55)

        print("Operator:", result["operator"])

        print("Name:", result["operator_name"])

        print("Success:", result["success"])

        print("Feasible:", result["feasible"])

        print("Complete:", result["complete"])

        print(
            "Inserted customers:",
            result["inserted_customers"]
        )

        print(
            "Inserted count:",
            result["inserted_count"]
        )

        print(
            "Remaining customers:",
            result["remaining_customers"]
        )

        print(
            "Fallback used:",
            result["fallback_used"]
        )

        print(
            "Evaluations:",
            result["evaluation_count"]
        )

        print(
            "Final cost:",
            result["objective"]["z_total"]
        )

        print("\nInsertion history:")

        for event in result["history"]:

            print(

                "Customer:", event["customer_id"],

                "| Mode:", event["mode"],

                "| Pair:", event["pair_id"],

                "| Cost:", round(event["cost"], 6),

                "| Probability:", round(
                    event["probability"], 4
                )
            )

        print("=" * 55)


# ==================================================
# TESTS
# ==================================================

if __name__ == "__main__":

    from pathlib import Path
    from dataclasses import replace

    from data_loader import load_instance
    from destroy_operators import DestroyOperators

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

    repairer = RepairOperators(
        instance,
        config,
        matrix,
        seed=0
    )

    # Create common destroyed solution

    destroyed = destroyer.destroy(
        solution,
        operator="D2",
        q=3
    )

    partial = destroyed["solution"]

    original_partial = deepcopy(partial)

    assert destroyed["removed_count"] == 3

    assert destroyed["feasible"]

    # TEST 1: Partial solution

    print("\n--- Partial Solution Test ---")

    assert len(partial.unserved_customers) == 3

    assert len(
        partial.get_served_customers()
    ) == 12

    print("Partial solution passed!")

    # TEST 2: Feasible insertion generation

    print("\n--- Insertion Generation Test ---")

    options = []

    customer_id = None

    for pending_id in partial.unserved_customers:

        options = (
            repairer.generate_feasible_insertions(
                partial,
                pending_id
            )
        )

        if options:

            customer_id = pending_id

            break

    assert len(options) > 0

    for option in options:

        assert option["evaluation"]["feasible"]

        assert customer_id not in (
            option["solution"].unserved_customers
        )

    print("Insertion options:", len(options))

    print("Insertion generation passed!")

    # TEST 3: Greedy selection

    print("\n--- Greedy Selection Test ---")

    best = repairer.find_best_cost_insertion(
        partial,
        customer_id
    )

    expected_cost = min(
        option["cost"]
        for option in options
    )

    assert abs(
        best["cost"] - expected_cost
    ) < 1e-9

    print("Greedy selection passed!")

    # TEST 4: Regret calculation

    print("\n--- Regret Calculation Test ---")

    sample = [

        {
            "cost": 4.0,
            "probability": 1.0,
            "customer_id": 1
        },

        {
            "cost": 12.0,
            "probability": 1.0,
            "customer_id": 1
        },

        {
            "cost": 15.0,
            "probability": 1.0,
            "customer_id": 1
        }
    ]

    assert repairer.calculate_regret(sample) == 8.0

    assert repairer.calculate_regret(
        sample[:1]
    ) == math.inf

    assert repairer.calculate_regret([]) is None

    print("Regret calculation passed!")

    # TEST 5: R1 Greedy repair

    print("\n--- R1 Greedy Repair Test ---")

    r1 = repairer.repair(
        partial,
        operator="R1"
    )

    repairer.print_report(r1)

    assert r1["success"]

    assert r1["complete"]

    assert r1["inserted_count"] == 3

    print("R1 passed!")

    # TEST 6: R2 Regret repair

    print("\n--- R2 Regret Repair Test ---")

    r2 = repairer.repair(
        partial,
        operator="R2"
    )

    repairer.print_report(r2)

    assert r2["success"]

    assert r2["complete"]

    assert r2["inserted_count"] == 3

    print("R2 passed!")

    # TEST 7: R3 Timeslot-aware repair

    print("\n--- R3 Timeslot Repair Test ---")

    r3 = repairer.repair(
        partial,
        operator="R3"
    )

    repairer.print_report(r3)

    assert r3["success"]

    assert r3["complete"]

    assert r3["inserted_count"] == 3

    print("R3 passed!")

    # TEST 8: Customer conservation

    print("\n--- Customer Conservation Test ---")

    for result in (r1, r2, r3):

        assigned = (
            result["solution"]
            .get_served_customers()
        )

        assert len(assigned) == 15

        assert set(assigned) == set(range(1, 16))

        assert result[
            "solution"
        ].unserved_customers == []

    print("Customer conservation passed!")

    # TEST 9: Final hard feasibility

    print("\n--- Hard Feasibility Test ---")

    for result in (r1, r2, r3):

        validation = (
            repairer.objective.validator
            .validate_solution(
                result["solution"],
                allow_unserved=False,
                fail_fast=False
            )
        )

        assert validation["feasible"]

        assert validation["violation_count"] == 0

    print("Hard feasibility passed!")

    # TEST 10: Stochastic instance

    print("\n--- Stochastic Repair Test ---")

    stochastic_config = deepcopy(config)

    stochastic_config.data["deterministic"] = False

    stochastic_instance = replace(

        instance,

        customers=tuple(

            replace(

                customer,

                home_probabilities=(
                    0.35,
                    0.50,
                    0.95,
                    0.85,
                    0.70,
                    0.60,
                    0.55,
                    0.45
                )
            )

            for customer in instance.customers
        )
    )

    stochastic_repairer = RepairOperators(
        stochastic_instance,
        stochastic_config,
        DistanceMatrix(stochastic_instance),
        seed=0
    )

    stochastic_result = (
        stochastic_repairer.repair(
            partial,
            operator="R3"
        )
    )

    stochastic_repairer.print_report(
        stochastic_result
    )

    assert stochastic_result["success"]

    assert stochastic_result["inserted_count"] == 3

    print("Stochastic repair passed!")

    # TEST 11: Probability selection

    print("\n--- Probability Selection Test ---")

    stochastic_options = (
        stochastic_repairer.generate_feasible_insertions(
            partial,
            customer_id
        )
    )

    assert stochastic_options

    probability_best = (
        stochastic_repairer
        .find_best_probability_insertion(
            partial,
            customer_id
        )
    )

    max_probability = max(

        option["probability"]

        for option in stochastic_options
    )

    assert abs(

        probability_best["probability"]

        - max_probability

    ) < 1e-9

    tied_options = [

        option

        for option in stochastic_options

        if abs(
            option["probability"]
            - max_probability
        ) < 1e-9
    ]

    assert abs(

        probability_best["cost"]

        - min(
            option["cost"]
            for option in tied_options
        )

    ) < 1e-9

    print("Probability selection passed!")

    # TEST 12: Already complete solution

    print("\n--- Complete Solution Test ---")

    for operator in ("R1", "R2", "R3"):

        unchanged = repairer.repair(
            solution,
            operator=operator
        )

        assert unchanged["success"]

        assert unchanged["inserted_count"] == 0

        assert unchanged["solution"] == original

    print("Complete solution passed!")

    # TEST 13: Invalid operator

    print("\n--- Invalid Operator Test ---")

    try:

        repairer.repair(
            partial,
            operator="R99"
        )

        raise AssertionError(
            "Invalid operator accepted"
        )

    except ValueError:

        print("Invalid operator correctly rejected!")

    # TEST 14: Original solutions unchanged

    print("\n--- Original Solution Test ---")

    assert solution == original

    assert partial == original_partial

    print("Original solutions unchanged!")

    # TEST 15: Reproducibility

    print("\n--- Reproducibility Test ---")

    repeated = repairer.repair(
        partial,
        operator="R1"
    )

    assert repeated["solution"] == r1["solution"]

    assert abs(

        repeated["objective"]["z_total"]

        - r1["objective"]["z_total"]

    ) < 1e-9

    print("Reproducibility passed!")

    # TEST 16: Destroy-repair combinations

    print("\n--- Destroy-Repair Integration Test ---")

    combination_results = []

    for destroy_operator in (
        "D1", "D2", "D3", "D4"
    ):

        destroyed_result = destroyer.destroy(
            solution,
            operator=destroy_operator,
            q=3
        )

        for repair_operator in (
            "R1", "R2", "R3"
        ):

            repaired = repairer.repair(

                destroyed_result["solution"],

                operator=repair_operator
            )

            combination_results.append({

                "destroy": destroy_operator,

                "repair": repair_operator,

                "success": repaired["success"],

                "cost": repaired[
                    "objective"
                ]["z_total"]
            })

            print(

                destroy_operator,

                "+",

                repair_operator,

                "| Success:", repaired["success"],

                "| Cost:", round(
                    repaired["objective"]["z_total"],
                    6
                )
            )

            if repaired["success"]:

                assigned = (
                    repaired["solution"]
                    .get_served_customers()
                )

                assert len(assigned) == 15

                assert set(assigned) == set(
                    range(1, 16)
                )

                assert repaired["feasible"]

                assert repaired["complete"]

    assert len(combination_results) == 12

    successful = sum(

        item["success"]

        for item in combination_results
    )

    assert successful > 0

    print(
        "Successful combinations:",
        successful,
        "/ 12"
    )

    print("Destroy-repair integration passed!")

    print("\nALL REPAIR OPERATOR TESTS PASSED!")
