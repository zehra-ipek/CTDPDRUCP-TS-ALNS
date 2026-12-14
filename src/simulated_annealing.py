
import math
import random

from config import Config


class SimulatedAnnealing:

    EPSILON = 1e-9

    def __init__(
        self,
        config: Config,
        seed=0
    ):

        self.config = config

        self.seed = seed

        self.random = random.Random(seed)

        self.initial_temperature = float(
            config.get(
                "alns",
                "sa_initial_temperature"
            )
        )

        self.cooling_rate = float(
            config.get(
                "alns",
                "sa_cooling_rate"
            )
        )

        self.minimum_temperature = 1e-9

        self.validate_parameters()

        self.reset()

    # 1. Parameter validation

    def validate_parameters(self):

        if (
            not math.isfinite(
                self.initial_temperature
            )
            or self.initial_temperature
            < self.minimum_temperature
        ):

            raise ValueError(
                "Invalid initial temperature"
            )

        if not (
            0 < self.cooling_rate < 1
        ):

            raise ValueError(
                "Invalid cooling rate"
            )

    # 2. Reset algorithm

    def reset(self):

        self.random.seed(self.seed)

        self.temperature = (
            self.initial_temperature
        )

        self.iteration = 0

        self.history = []

        self.statistics = {

            "accepted_better": 0,

            "accepted_equal": 0,

            "accepted_worse": 0,

            "rejected_worse": 0,

            "rejected_infeasible": 0
        }

    # 3. Calculate cost difference

    def calculate_delta(
        self,
        current_cost,
        candidate_cost
    ):

        return (
            candidate_cost - current_cost
        )

    # 4. Acceptance probability

    def acceptance_probability(
        self,
        current_cost,
        candidate_cost,
        feasible=True
    ):

        if not feasible:
            return 0.0

        if not math.isfinite(current_cost):
            raise ValueError(
                "Current cost must be finite"
            )

        if not math.isfinite(candidate_cost):
            return 0.0

        delta = self.calculate_delta(
            current_cost,
            candidate_cost
        )

        if delta <= 0:

            return 1.0

        if self.temperature <= (
            self.minimum_temperature
        ):

            return 0.0

        probability = math.exp(

            -delta / self.temperature
        )

        return probability

    # 5. Make acceptance decision

    def decide(
        self,
        current_cost,
        candidate_cost,
        feasible=True
    ):

        if not math.isfinite(current_cost):

            raise ValueError(
                "Current cost must be finite"
            )

        delta = self.calculate_delta(
            current_cost,
            candidate_cost
        )

        probability = (
            self.acceptance_probability(
                current_cost,
                candidate_cost,
                feasible
            )
        )

        random_value = None

        if (
            not feasible
            or not math.isfinite(candidate_cost)
        ):

            accepted = False

            outcome = "rejected_infeasible"

        elif delta < 0:

            accepted = True

            outcome = "accepted_better"

        elif delta == 0:

            accepted = True

            outcome = "accepted_equal"

        else:

            random_value = self.random.random()

            accepted = (
                random_value < probability
            )

            if accepted:

                outcome = "accepted_worse"

            else:

                outcome = "rejected_worse"

        return {

            "accepted": accepted,

            "outcome": outcome,

            "current_cost": current_cost,

            "candidate_cost": candidate_cost,

            "delta": delta,

            "temperature": self.temperature,

            "probability": probability,

            "random_value": random_value,

            "feasible": (

                feasible

                and math.isfinite(candidate_cost)
            )
        }

    # 6. Cooling schedule

    def cool_down(self):

        self.temperature = max(

            self.minimum_temperature,

            self.temperature
            * self.cooling_rate
        )

        return self.temperature

    # 7. Record iteration

    def step(
        self,
        current_cost,
        candidate_cost,
        feasible=True
    ):

        result = self.decide(

            current_cost,

            candidate_cost,

            feasible
        )

        self.iteration += 1

        outcome = result["outcome"]

        self.statistics[outcome] += 1

        old_temperature = self.temperature

        new_temperature = self.cool_down()

        event = {

            **result,

            "iteration": self.iteration,

            "old_temperature": old_temperature,

            "new_temperature": new_temperature
        }

        self.history.append(event)

        return event

    # 8. Calculate theoretical temperature

    def get_temperature_at(
        self,
        iteration
    ):

        if (
            not isinstance(iteration, int)
            or iteration < 0
        ):

            raise ValueError(
                "Invalid iteration"
            )

        return max(

            self.minimum_temperature,

            self.initial_temperature

            * self.cooling_rate ** iteration
        )

    # 9. Acceptance rate

    def get_acceptance_rate(self):

        if self.iteration == 0:

            return 0.0

        accepted = (

            self.statistics["accepted_better"]

            + self.statistics["accepted_equal"]

            + self.statistics["accepted_worse"]
        )

        return accepted / self.iteration

    # 10. Summary

    def get_summary(self):

        accepted = (

            self.statistics["accepted_better"]

            + self.statistics["accepted_equal"]

            + self.statistics["accepted_worse"]
        )

        rejected = (

            self.statistics["rejected_worse"]

            + self.statistics[
                "rejected_infeasible"
            ]
        )

        return {

            "iterations": self.iteration,

            "initial_temperature": (
                self.initial_temperature
            ),

            "final_temperature": (
                self.temperature
            ),

            "cooling_rate": self.cooling_rate,

            "accepted_count": accepted,

            "rejected_count": rejected,

            "acceptance_rate": (
                self.get_acceptance_rate()
            ),

            **self.statistics
        }

    # 11. Print report

    def print_report(self):

        summary = self.get_summary()

        print("\n" + "=" * 55)

        print("SIMULATED ANNEALING REPORT")

        print("=" * 55)

        print(
            "Iterations:",
            summary["iterations"]
        )

        print(
            "Initial temperature:",
            summary["initial_temperature"]
        )

        print(
            "Final temperature:",
            round(
                summary["final_temperature"],
                6
            )
        )

        print(
            "Cooling rate:",
            summary["cooling_rate"]
        )

        print(
            "Accepted better:",
            summary["accepted_better"]
        )

        print(
            "Accepted equal:",
            summary["accepted_equal"]
        )

        print(
            "Accepted worse:",
            summary["accepted_worse"]
        )

        print(
            "Rejected worse:",
            summary["rejected_worse"]
        )

        print(
            "Rejected infeasible:",
            summary["rejected_infeasible"]
        )

        print(
            "Acceptance rate:",
            f"{summary['acceptance_rate']:.2%}"
        )

        print("=" * 55)


# ==================================================
# TESTS
# ==================================================

if __name__ == "__main__":

    from pathlib import Path
    from copy import deepcopy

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

    sa = SimulatedAnnealing(
        config,
        seed=0
    )

    # TEST 1: Initial parameters

    print("\n--- Initial Parameters Test ---")

    assert sa.initial_temperature == 100

    assert sa.temperature == 100

    assert sa.cooling_rate == 0.98

    assert sa.iteration == 0

    print("Initial parameters passed!")

    # TEST 2: Cost difference

    print("\n--- Cost Difference Test ---")

    assert sa.calculate_delta(
        80, 70
    ) == -10

    assert sa.calculate_delta(
        80, 90
    ) == 10

    assert sa.calculate_delta(
        80, 80
    ) == 0

    print("Cost difference passed!")

    # TEST 3: Better solution

    print("\n--- Better Solution Test ---")

    better = sa.decide(
        80,
        70
    )

    assert better["accepted"]

    assert better["probability"] == 1.0

    assert better["outcome"] == (
        "accepted_better"
    )

    print("Better solution passed!")

    # TEST 4: Equal solution

    print("\n--- Equal Solution Test ---")

    equal = sa.decide(
        80,
        80
    )

    assert equal["accepted"]

    assert equal["probability"] == 1.0

    assert equal["outcome"] == (
        "accepted_equal"
    )

    print("Equal solution passed!")

    # TEST 5: Worse solution probability

    print("\n--- Worse Probability Test ---")

    probability = sa.acceptance_probability(
        80,
        90
    )

    expected = math.exp(-10 / 100)

    assert abs(
        probability - expected
    ) < 1e-9

    print("Probability:", probability)

    print("Worse probability passed!")

    # TEST 6: Accepted worse solution

    print("\n--- Accepted Worse Test ---")

    sa.reset()

    # Seed 0 produces a random value
    # below exp(-10 / 100).

    worse = sa.decide(
        80,
        90
    )

    assert worse["accepted"]

    assert worse["outcome"] == (
        "accepted_worse"
    )

    print(
        "Random value:",
        worse["random_value"]
    )

    print(
        "Probability:",
        worse["probability"]
    )

    print("Accepted worse passed!")

    # TEST 7: Rejected worse solution

    print("\n--- Rejected Worse Test ---")

    sa.reset()

    worse = sa.decide(
        80,
        1080
    )

    assert not worse["accepted"]

    assert worse["outcome"] == (
        "rejected_worse"
    )

    print("Rejected worse passed!")

    # TEST 8: Infeasible solution

    print("\n--- Infeasible Solution Test ---")

    infeasible = sa.decide(

        current_cost=80,

        candidate_cost=50,

        feasible=False
    )

    assert not infeasible["accepted"]

    assert infeasible["probability"] == 0

    assert infeasible["outcome"] == (
        "rejected_infeasible"
    )

    print("Infeasible solution passed!")

    # TEST 9: Non-finite candidate cost

    print("\n--- Non-Finite Cost Test ---")

    for cost in (
        math.inf,
        -math.inf,
        math.nan
    ):

        result = sa.decide(
            80,
            cost
        )

        assert not result["accepted"]

        assert result["probability"] == 0

    print("Non-finite cost passed!")

    # TEST 10: Cooling schedule

    print("\n--- Cooling Schedule Test ---")

    sa.reset()

    sa.cool_down()

    assert abs(
        sa.temperature - 98
    ) < 1e-9

    sa.cool_down()

    assert abs(
        sa.temperature - 96.04
    ) < 1e-9

    print("Cooling schedule passed!")

    # TEST 11: Temperature effect

    print("\n--- Temperature Effect Test ---")

    sa.reset()

    high_probability = (
        sa.acceptance_probability(
            80, 90
        )
    )

    sa.temperature = 10

    low_probability = (
        sa.acceptance_probability(
            80, 90
        )
    )

    assert low_probability < high_probability

    print(
        "High temperature probability:",
        high_probability
    )

    print(
        "Low temperature probability:",
        low_probability
    )

    print("Temperature effect passed!")

    # TEST 12: Theoretical temperature

    print("\n--- Theoretical Temperature Test ---")

    sa.reset()

    for iteration in range(1, 101):

        sa.cool_down()

        expected = sa.get_temperature_at(
            iteration
        )

        assert abs(

            sa.temperature - expected

        ) < 1e-9

    print(
        "Temperature after 100 iterations:",
        sa.temperature
    )

    print("Theoretical temperature passed!")

    # TEST 13: Minimum temperature

    print("\n--- Minimum Temperature Test ---")

    sa.reset()

    for _ in range(5000):

        sa.cool_down()

    assert sa.temperature == (
        sa.minimum_temperature
    )

    assert sa.acceptance_probability(
        80, 90
    ) == 0

    assert sa.acceptance_probability(
        80, 70
    ) == 1

    print("Minimum temperature passed!")

    # TEST 14: Step and statistics

    print("\n--- Step Statistics Test ---")

    sa.reset()

    event = sa.step(
        80,
        70
    )

    assert event["accepted"]

    assert event["iteration"] == 1

    assert event["old_temperature"] == 100

    assert abs(
        event["new_temperature"] - 98
    ) < 1e-9

    assert sa.statistics[
        "accepted_better"
    ] == 1

    assert len(sa.history) == 1

    assert sa.get_acceptance_rate() == 1.0

    print("Step statistics passed!")

    # TEST 15: Infeasible iteration cooling

    print("\n--- Infeasible Cooling Test ---")

    sa.reset()

    event = sa.step(
        80,
        50,
        feasible=False
    )

    assert not event["accepted"]

    assert sa.iteration == 1

    assert sa.statistics[
        "rejected_infeasible"
    ] == 1

    assert abs(
        sa.temperature - 98
    ) < 1e-9

    print("Infeasible cooling passed!")

    # TEST 16: Reproducibility

    print("\n--- Reproducibility Test ---")

    first = SimulatedAnnealing(
        config,
        seed=42
    )

    second = SimulatedAnnealing(
        config,
        seed=42
    )

    for _ in range(100):

        result_a = first.step(
            80,
            90
        )

        result_b = second.step(
            80,
            90
        )

        assert result_a == result_b

    print("Reproducibility passed!")

    # TEST 17: Invalid parameters

    print("\n--- Invalid Parameters Test ---")

    invalid_config = deepcopy(config)

    invalid_config.data[
        "alns"
    ]["sa_cooling_rate"] = 1.5

    try:

        SimulatedAnnealing(
            invalid_config
        )

        raise AssertionError(
            "Invalid cooling rate accepted"
        )

    except ValueError:

        pass

    invalid_config = deepcopy(config)

    invalid_config.data[
        "alns"
    ]["sa_initial_temperature"] = -100

    try:

        SimulatedAnnealing(
            invalid_config
        )

        raise AssertionError(
            "Invalid temperature accepted"
        )

    except ValueError:

        pass

    print("Invalid parameters passed!")

    # TEST 18: Adaptive weights integration

    print("\n--- Adaptive Weights Integration Test ---")

    from adaptive_weights import (
        AdaptiveOperatorWeights
    )

    adaptive = AdaptiveOperatorWeights(
        config,
        seed=0
    )

    sa.reset()

    selected = adaptive.select_operators()

    event = sa.step(
        current_cost=80,
        candidate_cost=70
    )

    reward = adaptive.record_result(

        destroy_operator=selected["destroy"],

        repair_operator=selected["repair"],

        candidate_cost=70,

        current_cost=80,

        best_cost=80,

        accepted=event["accepted"],

        feasible=True
    )

    assert reward["outcome"] == "global_best"

    assert reward["reward"] == 33

    assert adaptive.iteration == 1

    assert sa.iteration == 1

    print("Adaptive weights integration passed!")

    # TEST 19: Simulated optimization

    print("\n--- Optimization Simulation Test ---")

    sa.reset()

    adaptive.reset()

    generator = random.Random(42)

    current_cost = 100.0

    best_cost = current_cost

    best_history = [best_cost]

    for iteration in range(100):

        selected = adaptive.select_operators()

        candidate_cost = max(

            1.0,

            current_cost
            + generator.uniform(-5, 8)
        )

        feasible = iteration % 11 != 0

        decision = sa.step(

            current_cost,

            candidate_cost,

            feasible
        )

        adaptive.record_result(

            destroy_operator=selected["destroy"],

            repair_operator=selected["repair"],

            candidate_cost=candidate_cost,

            current_cost=current_cost,

            best_cost=best_cost,

            accepted=decision["accepted"],

            feasible=feasible
        )

        if decision["accepted"]:

            current_cost = candidate_cost

            if current_cost < best_cost:

                best_cost = current_cost

        best_history.append(best_cost)

    assert sa.iteration == 100

    assert adaptive.iteration == 100

    assert best_cost <= 100

    assert all(

        best_history[i + 1]
        <= best_history[i]

        for i in range(
            len(best_history) - 1
        )
    )

    summary = sa.get_summary()

    assert (

        summary["accepted_count"]

        + summary["rejected_count"]

        == 100
    )

    assert summary[
        "rejected_infeasible"
    ] == 10

    assert summary["accepted_worse"] > 0

    print("Initial cost:", 100.0)

    print("Current cost:", current_cost)

    print("Best cost:", best_cost)

    sa.print_report()

    print("Optimization simulation passed!")

    # TEST 20: Reset

    print("\n--- Reset Test ---")

    sa.reset()

    assert sa.temperature == 100

    assert sa.iteration == 0

    assert sa.history == []

    assert all(

        count == 0

        for count in sa.statistics.values()
    )

    print("Reset passed!")

    print("\nALL SIMULATED ANNEALING TESTS PASSED!")
