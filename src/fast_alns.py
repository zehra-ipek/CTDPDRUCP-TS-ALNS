import math
import random
import time

from copy import deepcopy


class FastALNS:

    def __init__(self, config, seed=0):

        self.config = config
        self.seed = seed

        self.iterations = int(
            config.get("online_alns", "iterations")
        )

        self.remove_count = int(
            config.get("online_alns", "remove_count")
        )

        self.rng = random.Random(seed)

    def optimize(
        self,
        initial_solution,
        pair_id,
        generate_candidate,
        evaluate,
        validate_protection,
        iterations=None
    ):

        start = time.perf_counter()

        current = deepcopy(initial_solution)

        current_eval = evaluate(current)

        current_cost = float(
            current_eval["z_total"]
        )

        initial_cost = current_cost

        budget = (
            self.iterations
            if iterations is None
            else iterations
        )

        statistics = {
            "generated": 0,
            "accepted": 0,
            "infeasible": 0,
            "protected_rejections": 0,
            "non_improving": 0
        }

        history = [current_cost]

        for iteration in range(budget):

            candidate = generate_candidate(
                deepcopy(current),
                pair_id,
                self.remove_count,
                self.rng
            )

            statistics["generated"] += 1

            if candidate is None:

                statistics["infeasible"] += 1

                history.append(current_cost)

                continue

            if not validate_protection(candidate):

                statistics["protected_rejections"] += 1

                history.append(current_cost)

                continue

            evaluation = evaluate(candidate)

            candidate_cost = float(
                evaluation["z_total"]
            )

            if (
                not evaluation["feasible"]
                or not math.isfinite(candidate_cost)
            ):

                statistics["infeasible"] += 1

                history.append(current_cost)

                continue

            # Greedy acceptance:
            # Accept only a feasible improvement.

            if candidate_cost < current_cost - 1e-9:

                current = deepcopy(candidate)

                current_cost = candidate_cost

                current_eval = evaluation

                statistics["accepted"] += 1

            else:

                statistics["non_improving"] += 1

            history.append(current_cost)

        return {
            "algorithm": "Fast-ALNS",
            "pair_id": pair_id,
            "success": (
                current_eval["feasible"]
                and math.isfinite(current_cost)
            ),
            "solution": current,
            "initial_cost": initial_cost,
            "final_cost": current_cost,
            "improved": (
                current_cost < initial_cost - 1e-9
            ),
            "iterations": budget,
            "elapsed_time": (
                time.perf_counter() - start
            ),
            "statistics": statistics,
            "history": history
        }


if __name__ == "__main__":

    class TestConfig:

        def get(self, section, parameter):

            values = {
                "iterations": 20,
                "remove_count": 2
            }

            return values[parameter]


    optimizer = FastALNS(
        TestConfig(),
        seed=0
    )

    initial = {
        "cost": 100.0,
        "feasible": True,
        "protected": True
    }


    def evaluate(solution):

        return {
            "z_total": solution["cost"],
            "feasible": solution["feasible"]
        }


    def protect(solution):

        return solution["protected"]


    def improve(solution, pair_id, q, rng):

        solution["cost"] -= 1.0

        return solution


    print("\n--- Configuration Test ---")

    assert optimizer.iterations == 20

    assert optimizer.remove_count == 2

    print("Configuration passed!")


    print("\n--- Greedy Improvement Test ---")

    result = optimizer.optimize(
        initial,
        1,
        improve,
        evaluate,
        protect
    )

    assert result["final_cost"] == 80.0

    assert result["improved"] is True

    assert result["statistics"]["accepted"] == 20

    print("Greedy improvement passed!")


    print("\n--- Original Solution Protection ---")

    assert initial["cost"] == 100.0

    print("Original solution protected!")


    print("\n--- Worse Candidate Rejection ---")

    def worse(solution, pair_id, q, rng):

        solution["cost"] += 5.0

        return solution

    result = optimizer.optimize(
        initial,
        1,
        worse,
        evaluate,
        protect
    )

    assert result["final_cost"] == 100.0

    assert (
        result["statistics"]["non_improving"]
        == 20
    )

    print("Worse candidates rejected!")


    print("\n--- Infeasible Candidate Rejection ---")

    def infeasible(solution, pair_id, q, rng):

        solution["cost"] -= 10.0

        solution["feasible"] = False

        return solution

    result = optimizer.optimize(
        initial,
        1,
        infeasible,
        evaluate,
        protect
    )

    assert result["final_cost"] == 100.0

    assert result["statistics"]["infeasible"] == 20

    print("Infeasible candidates rejected!")


    print("\n--- Frozen Route Protection Test ---")

    def invalid_route(solution, pair_id, q, rng):

        solution["cost"] -= 20.0

        solution["protected"] = False

        return solution

    result = optimizer.optimize(
        initial,
        1,
        invalid_route,
        evaluate,
        protect
    )

    assert result["final_cost"] == 100.0

    assert (
        result["statistics"]["protected_rejections"]
        == 20
    )

    print("Frozen route protected!")


    print("\n--- Monotonic Cost Test ---")

    result = optimizer.optimize(
        initial,
        1,
        improve,
        evaluate,
        protect
    )

    history = result["history"]

    assert all(
        history[i] >= history[i + 1]
        for i in range(len(history) - 1)
    )

    print("Monotonic cost passed!")


    print("\n--- Runtime Measurement Test ---")

    assert result["elapsed_time"] >= 0

    print(result)

    print("Runtime measurement passed!")

    print("\nALL FAST ALNS CORE TESTS PASSED!")