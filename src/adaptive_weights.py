
import random
import math

from config import Config


class AdaptiveOperatorWeights:

    EPSILON = 1e-9

    DESTROY_OPERATORS = (
        "D1", "D2", "D3", "D4"
    )

    REPAIR_OPERATORS = (
        "R1", "R2", "R3"
    )

    def __init__(
        self,
        config: Config,
        seed=0
    ):

        self.config = config

        self.seed = seed

        self.random = random.Random(seed)

        self.initial_weight = float(
            config.get(
                "alns",
                "operator_weight_init"
            )
        )

        self.reaction_factor = float(
            config.get(
                "alns",
                "reaction_factor"
            )
        )

        self.persistence = (
            1.0 - self.reaction_factor
        )

        self.rewards = {

            "global_best": float(
                config.get(
                    "alns",
                    "reward_global_best"
                )
            ),

            "improvement": float(
                config.get(
                    "alns",
                    "reward_improve"
                )
            ),

            "accepted_worse": float(
                config.get(
                    "alns",
                    "reward_accept_worse"
                )
            ),

            "rejected": 0.0,

            "infeasible": 0.0
        }

        self.validate_parameters()

        self.reset()

    # 1. Validate parameters

    def validate_parameters(self):

        if (
            not math.isfinite(self.initial_weight)
            or self.initial_weight <= 0
        ):

            raise ValueError(
                "Initial weight must be positive"
            )

        if not (
            0 < self.reaction_factor < 1
        ):

            raise ValueError(
                "Invalid reaction factor"
            )

        for reward in self.rewards.values():

            if (
                not math.isfinite(reward)
                or reward < 0
            ):

                raise ValueError(
                    "Invalid reward"
                )

    # 2. Initialize operator statistics

    def create_operator_statistics(
        self,
        operators
    ):

        return {

            operator: {

                "weight": self.initial_weight,

                "score": 0.0,

                "usage_count": 0,

                "selection_count": 0,

                "global_best_count": 0,

                "improvement_count": 0,

                "accepted_worse_count": 0,

                "rejected_count": 0,

                "infeasible_count": 0
            }

            for operator in operators
        }

    # 3. Reset all statistics

    def reset(self):

        self.random.seed(self.seed)

        self.destroy_statistics = (
            self.create_operator_statistics(
                tuple(o for o in self.DESTROY_OPERATORS if not (self.config.data.get("disable_probability_operators", False) and o == "D4"))
            )
        )

        self.repair_statistics = (
            self.create_operator_statistics(
                tuple(o for o in self.REPAIR_OPERATORS if not (self.config.data.get("disable_probability_operators", False) and o == "R3"))
            )
        )

        self.history = []

        self.iteration = 0

    # 4. Get operator group

    def get_statistics(self, group):

        if group == "destroy":

            return self.destroy_statistics

        if group == "repair":

            return self.repair_statistics

        raise ValueError(
            f"Unknown operator group: {group}"
        )

    # 5. Get current weights

    def get_weights(self, group):

        statistics = self.get_statistics(
            group
        )

        return {

            operator: data["weight"]

            for operator, data
            in statistics.items()
        }

    # 6. Calculate selection probabilities

    def get_probabilities(self, group):

        weights = self.get_weights(group)

        total_weight = sum(
            weights.values()
        )

        if total_weight <= 0:

            probability = 1.0 / len(weights)

            return {

                operator: probability

                for operator in weights
            }

        return {

            operator: weight / total_weight

            for operator, weight
            in weights.items()
        }

    # 7. Roulette wheel selection

    def roulette_wheel(self, group):

        statistics = self.get_statistics(
            group
        )

        probabilities = (
            self.get_probabilities(group)
        )

        operators = list(
            probabilities.keys()
        )

        random_value = self.random.random()

        cumulative = 0.0

        selected = operators[-1]

        for operator in operators:

            cumulative += (
                probabilities[operator]
            )

            if random_value < cumulative:

                selected = operator

                break

        statistics[selected][
            "selection_count"
        ] += 1

        return selected

    # 8. Select destroy operator

    def select_destroy(self):

        return self.roulette_wheel(
            "destroy"
        )

    # 9. Select repair operator

    def select_repair(self):

        return self.roulette_wheel(
            "repair"
        )

    # 10. Select operator pair

    def select_operators(self):

        return {

            "destroy": self.select_destroy(),

            "repair": self.select_repair()
        }

    # 11. Get reward

    def get_reward(self, outcome):

        if outcome not in self.rewards:

            raise ValueError(
                f"Unknown outcome: {outcome}"
            )

        return self.rewards[outcome]

    # 12. Determine iteration outcome

    def determine_outcome(
        self,
        candidate_cost,
        current_cost,
        best_cost,
        accepted,
        feasible=True,
        hard_feasible=None
    ):

        if not feasible:

            return "infeasible"

        if not math.isfinite(candidate_cost):

            return "infeasible"

        if not accepted:

            return "rejected"

        if hard_feasible is None:

            hard_feasible = feasible

        if (

            hard_feasible

            and candidate_cost
            < best_cost - self.EPSILON
        ):

            return "global_best"

        if (

            candidate_cost

            < current_cost - self.EPSILON
        ):

            return "improvement"

        return "accepted_worse"

    # 13. Update one operator

    def update_operator(
        self,
        group,
        operator,
        outcome
    ):

        statistics = self.get_statistics(
            group
        )

        if operator not in statistics:

            raise ValueError(
                f"Unknown operator: {operator}"
            )

        reward = self.get_reward(
            outcome
        )

        data = statistics[operator]

        old_weight = data["weight"]

        data["score"] += reward

        data["usage_count"] += 1

        data[
            f"{outcome}_count"
        ] += 1

        average_score = (

            data["score"]

            / data["usage_count"]
        )

        new_weight = (

            self.persistence * old_weight

            + self.reaction_factor
            * average_score
        )

        # Prevent permanent elimination

        new_weight = max(
            new_weight,
            self.EPSILON
        )

        data["weight"] = new_weight

        return {

            "group": group,

            "operator": operator,

            "outcome": outcome,

            "reward": reward,

            "old_weight": old_weight,

            "new_weight": new_weight,

            "average_score": average_score,

            "usage_count": data["usage_count"]
        }

    # 14. Update both selected operators

    def update(
        self,
        destroy_operator,
        repair_operator,
        outcome
    ):

        # Validate before modifying statistics

        if destroy_operator not in (
            self.destroy_statistics
        ):

            raise ValueError(
                "Invalid destroy operator"
            )

        if repair_operator not in (
            self.repair_statistics
        ):

            raise ValueError(
                "Invalid repair operator"
            )

        reward = self.get_reward(
            outcome
        )

        destroy_result = (
            self.update_operator(
                "destroy",
                destroy_operator,
                outcome
            )
        )

        repair_result = (
            self.update_operator(
                "repair",
                repair_operator,
                outcome
            )
        )

        self.iteration += 1

        event = {

            "iteration": self.iteration,

            "destroy_operator": destroy_operator,

            "repair_operator": repair_operator,

            "outcome": outcome,

            "reward": reward,

            "destroy_update": destroy_result,

            "repair_update": repair_result,

            "destroy_weights": self.get_weights(
                "destroy"
            ),

            "repair_weights": self.get_weights(
                "repair"
            ),

            "destroy_probabilities": (
                self.get_probabilities(
                    "destroy"
                )
            ),

            "repair_probabilities": (
                self.get_probabilities(
                    "repair"
                )
            )
        }

        self.history.append(event)

        return event

    # 15. Record candidate result

    def record_result(
        self,
        destroy_operator,
        repair_operator,
        candidate_cost,
        current_cost,
        best_cost,
        accepted,
        feasible=True,
        hard_feasible=None
    ):

        outcome = self.determine_outcome(

            candidate_cost=candidate_cost,

            current_cost=current_cost,

            best_cost=best_cost,

            accepted=accepted,

            feasible=feasible,

            hard_feasible=hard_feasible
        )

        return self.update(

            destroy_operator,

            repair_operator,

            outcome
        )

    # 16. Find highest-weight operator

    def get_best_operator(self, group):

        weights = self.get_weights(group)

        return max(
            weights,
            key=weights.get
        )

    # 17. Get summary

    def get_summary(self):

        result = {

            "iterations": self.iteration,

            "reaction_factor": (
                self.reaction_factor
            ),

            "persistence": self.persistence,

            "destroy": {},

            "repair": {}
        }

        for group in (
            "destroy",
            "repair"
        ):

            statistics = self.get_statistics(
                group
            )

            probabilities = (
                self.get_probabilities(group)
            )

            for operator, data in (
                statistics.items()
            ):

                usage = data["usage_count"]

                average_reward = (

                    data["score"] / usage

                    if usage > 0

                    else 0.0
                )

                result[group][operator] = {

                    **data,

                    "average_reward": (
                        average_reward
                    ),

                    "probability": (
                        probabilities[operator]
                    )
                }

        return result

    # 18. Print report

    def print_report(self):

        summary = self.get_summary()

        print("\n" + "=" * 75)

        print("ADAPTIVE OPERATOR WEIGHTS REPORT")

        print("=" * 75)

        print(
            "Iterations:",
            summary["iterations"]
        )

        print(
            "Reaction factor:",
            self.reaction_factor
        )

        print(
            "Persistence:",
            self.persistence
        )

        for group in (
            "destroy",
            "repair"
        ):

            print(
                "\n" + group.upper()
                + " OPERATORS"
            )

            print("-" * 75)

            print(

                f"{'Operator':<12}"

                f"{'Weight':>12}"

                f"{'Probability':>15}"

                f"{'Usage':>10}"

                f"{'Score':>12}"
            )

            for operator, data in (
                summary[group].items()
            ):

                print(

                    f"{operator:<12}"

                    f"{data['weight']:>12.4f}"

                    f"{data['probability']:>14.2%}"

                    f"{data['usage_count']:>10}"

                    f"{data['score']:>12.2f}"
                )

            print(
                "Highest-weight operator:",
                self.get_best_operator(group)
            )

        print("=" * 75)


# ==================================================
# TESTS
# ==================================================

if __name__ == "__main__":

    from pathlib import Path
    from copy import deepcopy
    from collections import Counter

    ROOT = Path(__file__).resolve().parent.parent

    experiment = (

        ROOT

        / "DATA"

        / "Parameter Settings"

        / "S_N100"
    )

    config = Config(

        experiment / "config_used.json"
    )

    adaptive = AdaptiveOperatorWeights(

        config,

        seed=0
    )

    # TEST 1: Initial weights

    print("\n--- Initial Weights Test ---")

    assert len(
        adaptive.get_weights("destroy")
    ) == 4

    assert len(
        adaptive.get_weights("repair")
    ) == 3

    for group in ("destroy", "repair"):

        assert all(

            weight == adaptive.initial_weight

            for weight in (
                adaptive.get_weights(group)
                .values()
            )
        )

    print("Initial weights passed!")

    # TEST 2: Initial probabilities

    print("\n--- Initial Probability Test ---")

    for probability in (

        adaptive.get_probabilities(
            "destroy"
        ).values()
    ):

        assert abs(
            probability - 0.25
        ) < 1e-9

    for probability in (

        adaptive.get_probabilities(
            "repair"
        ).values()
    ):

        assert abs(
            probability - 1 / 3
        ) < 1e-9

    print("Initial probabilities passed!")

    # TEST 3: Roulette wheel selection

    print("\n--- Roulette Wheel Test ---")

    for _ in range(100):

        selected = adaptive.select_operators()

        assert selected["destroy"] in (
            adaptive.DESTROY_OPERATORS
        )

        assert selected["repair"] in (
            adaptive.REPAIR_OPERATORS
        )

    print("Roulette wheel passed!")

    # TEST 4: Reward configuration

    print("\n--- Reward Configuration Test ---")

    assert adaptive.get_reward(
        "global_best"
    ) == 33

    assert adaptive.get_reward(
        "improvement"
    ) == 13

    assert adaptive.get_reward(
        "accepted_worse"
    ) == 9

    assert adaptive.get_reward(
        "rejected"
    ) == 0

    assert adaptive.get_reward(
        "infeasible"
    ) == 0

    print("Reward configuration passed!")

    # TEST 5: Global best update

    print("\n--- Global Best Update Test ---")

    adaptive.reset()

    result = adaptive.update(

        "D2",

        "R1",

        "global_best"
    )

    expected = (

        adaptive.persistence

        * adaptive.initial_weight

        + adaptive.reaction_factor * 33
    )

    assert abs(

        adaptive.get_weights("destroy")["D2"]

        - expected

    ) < 1e-9

    assert abs(

        adaptive.get_weights("repair")["R1"]

        - expected

    ) < 1e-9

    print("New D2 weight:", expected)

    print("Global best update passed!")

    # TEST 6: Unselected operators unchanged

    print("\n--- Unselected Operators Test ---")

    assert adaptive.get_weights(
        "destroy"
    )["D1"] == adaptive.initial_weight

    assert adaptive.get_weights(
        "repair"
    )["R2"] == adaptive.initial_weight

    print("Unselected operators passed!")

    # TEST 7: Rejected candidate

    print("\n--- Rejected Candidate Test ---")

    old_weight = adaptive.get_weights(
        "destroy"
    )["D1"]

    adaptive.update(

        "D1",

        "R2",

        "rejected"
    )

    new_weight = adaptive.get_weights(
        "destroy"
    )["D1"]

    assert new_weight < old_weight

    assert new_weight > 0

    print("Rejected candidate passed!")

    # TEST 8: Average reward

    print("\n--- Average Reward Test ---")

    adaptive.reset()

    adaptive.update(
        "D2",
        "R1",
        "global_best"
    )

    old_weight = adaptive.get_weights(
        "destroy"
    )["D2"]

    adaptive.update(
        "D2",
        "R1",
        "improvement"
    )

    expected_average = (33 + 13) / 2

    expected_weight = (

        adaptive.persistence * old_weight

        + adaptive.reaction_factor
        * expected_average
    )

    assert abs(

        adaptive.get_weights("destroy")["D2"]

        - expected_weight

    ) < 1e-9

    assert adaptive.destroy_statistics[
        "D2"
    ]["usage_count"] == 2

    assert adaptive.destroy_statistics[
        "D2"
    ]["score"] == 46

    print("Average reward:", expected_average)

    print("Average reward passed!")

    # TEST 9: Outcome classification

    print("\n--- Outcome Classification Test ---")

    assert adaptive.determine_outcome(

        70, 90, 80, True

    ) == "global_best"

    assert adaptive.determine_outcome(

        85, 90, 80, True

    ) == "improvement"

    assert adaptive.determine_outcome(

        95, 90, 80, True

    ) == "accepted_worse"

    assert adaptive.determine_outcome(

        95, 90, 80, False

    ) == "rejected"

    assert adaptive.determine_outcome(

        70, 90, 80, False, False

    ) == "infeasible"

    assert adaptive.determine_outcome(

        70, 90, 80, True,

        feasible=True,

        hard_feasible=False

    ) == "improvement"

    print("Outcome classification passed!")

    # TEST 10: Probability normalization

    print("\n--- Probability Normalization Test ---")

    for group in ("destroy", "repair"):

        probabilities = (
            adaptive.get_probabilities(group)
        )

        assert abs(

            sum(probabilities.values()) - 1.0

        ) < 1e-9

        assert all(

            probability > 0

            for probability
            in probabilities.values()
        )

    print("Probability normalization passed!")

    # TEST 11: Repeated rejection

    print("\n--- Minimum Weight Test ---")

    minimum_test = AdaptiveOperatorWeights(
        config
    )

    for _ in range(1000):

        minimum_test.update_operator(

            "destroy",

            "D4",

            "infeasible"
        )

    assert minimum_test.get_weights(
        "destroy"
    )["D4"] >= minimum_test.EPSILON

    print("Minimum weight passed!")

    # TEST 12: Weighted selection distribution

    print("\n--- Weighted Distribution Test ---")

    distribution_test = (
        AdaptiveOperatorWeights(
            config,
            seed=42
        )
    )

    distribution_test.update(

        "D2",

        "R1",

        "global_best"
    )

    selections = Counter(

        distribution_test.select_destroy()

        for _ in range(10000)
    )

    probabilities = (
        distribution_test.get_probabilities(
            "destroy"
        )
    )

    for operator in selections:

        observed = (
            selections[operator] / 10000
        )

        expected = probabilities[operator]

        assert abs(
            observed - expected
        ) < 0.03

    assert selections["D2"] == max(
        selections.values()
    )

    print("Selections:", selections)

    print("Weighted distribution passed!")

    # TEST 13: Reproducibility

    print("\n--- Reproducibility Test ---")

    first = AdaptiveOperatorWeights(
        config,
        seed=42
    )

    second = AdaptiveOperatorWeights(
        config,
        seed=42
    )

    for _ in range(100):

        assert (

            first.select_operators()

            == second.select_operators()
        )

    print("Reproducibility passed!")

    # TEST 14: Invalid inputs

    print("\n--- Invalid Input Test ---")

    original_summary = deepcopy(
        adaptive.get_summary()
    )

    invalid_cases = [

        ("D99", "R1", "global_best"),

        ("D1", "R99", "global_best"),

        ("D1", "R1", "unknown")
    ]

    for destroy, repair, outcome in (
        invalid_cases
    ):

        try:

            adaptive.update(
                destroy,
                repair,
                outcome
            )

            raise AssertionError(
                "Invalid input accepted"
            )

        except ValueError:

            pass

    assert adaptive.get_summary() == (
        original_summary
    )

    print("Invalid inputs passed!")

    # TEST 15: Simulated ALNS iterations

    print("\n--- ALNS Simulation Test ---")

    adaptive.reset()

    for iteration in range(100):

        selected = adaptive.select_operators()

        if iteration % 10 == 0:

            outcome = "global_best"

        elif iteration % 3 == 0:

            outcome = "improvement"

        elif iteration % 2 == 0:

            outcome = "accepted_worse"

        else:

            outcome = "rejected"

        adaptive.update(

            selected["destroy"],

            selected["repair"],

            outcome
        )

    assert adaptive.iteration == 100

    assert len(adaptive.history) == 100

    for group in ("destroy", "repair"):

        statistics = adaptive.get_statistics(
            group
        )

        total_usage = sum(

            data["usage_count"]

            for data in statistics.values()
        )

        assert total_usage == 100

        assert all(

            data["weight"] > 0

            for data in statistics.values()
        )

    adaptive.print_report()

    print("ALNS simulation passed!")

    # TEST 16: Reset

    print("\n--- Reset Test ---")

    adaptive.reset()

    assert adaptive.iteration == 0

    assert adaptive.history == []

    for group in ("destroy", "repair"):

        for data in (

            adaptive.get_statistics(group)
            .values()
        ):

            assert data["usage_count"] == 0

            assert data["score"] == 0

            assert data["selection_count"] == 0

            assert data["weight"] == (
                adaptive.initial_weight
            )

    print("Reset passed!")

    print("\nALL ADAPTIVE WEIGHT TESTS PASSED!")
