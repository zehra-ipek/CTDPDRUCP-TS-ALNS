from time_budget import bounded_call

import math
import random
import time


from copy import deepcopy

from config import Config
from efprc import EFPRC
from alns import ALNS
from objective import ObjectiveCalculator

from vehicle_pair_elimination import VehiclePairElimination
from tabu_memory import TabuMemory
from tabu_neighborhood import TabuNeighborhood
from adaptive_operator_selector import AdaptiveOperatorSelector


class TSALNS:

    def __init__(
        self,
        instance,
        config,
        matrix,
        seed=0
    ):

        self.instance = instance
        self.config = config
        self.matrix = matrix
        self.seed = seed

        # E2: Diversified Repair
        self.diversified_repair = True
        #E3
        self.adaptive_selection = False
        #E4
        self.hybrid_repair = False

        self.operator_selector = AdaptiveOperatorSelector(
            seed=self.seed
        )

        self.rng = random.Random(seed)

        self.parameters = self.get_parameters(
            len(instance.customers)
        )

        self.objective = ObjectiveCalculator(
            instance, config, matrix
        )

        self.efprc = EFPRC(
            instance, config, matrix, seed=seed
        )

        self.alns = ALNS(
            instance, config, matrix, seed=seed
        )

        self.memory = TabuMemory(
            tenure_min=self.parameters["tenure_min"],
            tenure_max=self.parameters["tenure_max"],
            seed=seed
        )

        self.neighborhood = TabuNeighborhood(
            self.memory
        )

    @staticmethod
    def get_parameters(n):

        return Config.ts_parameters(n)

    def reset(self):

        self.rng = random.Random(self.seed)

        #E3
        self.operator_selector = AdaptiveOperatorSelector(
            seed=self.seed
        )

        self.memory = TabuMemory(
            tenure_min=self.parameters["tenure_min"],
            tenure_max=self.parameters["tenure_max"],
            seed=self.seed
        )

        self.neighborhood = TabuNeighborhood(
            self.memory
        )

        self.efprc = EFPRC(
            self.instance,
            self.config,
            self.matrix,
            seed=self.seed
        )

        self.alns = ALNS(
            self.instance,
            self.config,
            self.matrix,
            seed=self.seed
        )

        self.alns.configure_mode(True)

    def evaluate(self, solution):

        return self.objective.evaluate(
            solution,
            allow_unserved=False
        )

    def initialize_solution(
        self,
        initial_solution=None
    ):

        if initial_solution is None:

            result = self.efprc.run()

            if not result.get("success", False):

                raise RuntimeError(
                    "EFPRC initialization failed"
                )

            solution = deepcopy(
                result["solution"]
            )

        else:

            solution = deepcopy(
                initial_solution
            )

        evaluation = self.evaluate(solution)

        if (
            not evaluation["feasible"]
            or not evaluation["complete"]
            or not math.isfinite(
                evaluation["z_total"]
            )
        ):

            raise ValueError(
                "Initial solution must be feasible "
                "and complete"
            )

        return solution, evaluation

    @staticmethod
    def solution_signature(solution):

        pairs = []

        for pair in sorted(
            solution.vehicle_pairs,
            key=lambda item: item.pair_id
        ):

            sorties = sorted(
                (
                    sortie.launch_node,
                    tuple(sortie.customers),
                    sortie.recovery_node
                )

                for sortie in pair.sorties
            )

            pairs.append((
                pair.pair_id,
                tuple(pair.truck_route),
                tuple(sorties)
            ))

        return tuple(pairs)

    def generate_neighborhood(
            self,
            solution,
            neighborhood_size,
            global_best_cost=None,
            stagnation=0,
            time_budget=None
    ):

        candidates = []
        counts = {}
        by_operator = {}
        by_q = {}

        def record(reason, reward=0.0):

            counts[reason] = counts.get(reason, 0) + 1

            key = f"{destroy}/{repair}"
            bucket = by_operator.setdefault(key, {})
            bucket[reason] = bucket.get(reason, 0) + 1

            bucket = by_q.setdefault(str(q), {})
            bucket[reason] = bucket.get(reason, 0) + 1

            if self.adaptive_selection:
                self.operator_selector.update(
                    destroy,
                    repair,
                    reward
                )

        current_cost = None

        if self.adaptive_selection:
            current_cost = self.alns.hierarchy.evaluate(
                solution
            )["z_total"]

        current_signature = self.solution_signature(solution)
        seen = {current_signature}

        destroy_operators = [
            "D1", "D2", "D3", "D4"
        ]

        repair_operators = [
            "R1", "R2", "R3"
        ]

        attempts = 0

        max_attempts = neighborhood_size * 4

        while (
                len(candidates) < neighborhood_size
                and attempts < max_attempts
                and (
                        time_budget is None
                        or not time_budget.expired()
                )
        ):

            attempts += 1

            if self.adaptive_selection:

                destroy, repair = self.operator_selector.select()

            else:

                destroy = self.rng.choice(
                    destroy_operators
                )

                repair = self.rng.choice(
                    repair_operators
                )
            available = len(
                self.alns.destroy.get_removable_customers(solution)
            )

            q = self.rng.randint(
                min(2, available),
                min(5, available)
            )

            generated = bounded_call(time_budget, self.alns.generate_candidate,
                solution=deepcopy(solution),
                destroy_operator=destroy,
                repair_operator=repair,
                q=q,
                allow_relaxed=True,
                diversified_repair=self.diversified_repair,
                hybrid_repair=self.hybrid_repair,
                stagnation=stagnation
            )

            if generated is None and time_budget is not None and time_budget.expired():
                record("generation_failed")
                break

            if generated is None or (isinstance(generated, dict) and not generated.get("success", True)):
                details = generated if isinstance(generated, dict) else {}
                destroyed = details.get("destroy") or {}
                if destroyed.get("structural_feasible") is False:
                    record("destroy_failed")
                elif destroyed.get("removed_count") == 0:
                    record("zero_removed")
                elif details.get("repair") is not None:
                    record("repair_failed")
                else:
                    record("generation_failed")
                continue

            if isinstance(generated, dict):

                candidate_solution = generated.get(
                    "solution"
                )

            elif isinstance(generated, tuple):

                candidate_solution = generated[0]

            else:

                candidate_solution = generated

            if not hasattr(
                candidate_solution,
                "vehicle_pairs"
            ):
                record("invalid_solution")
                continue

            signature = self.solution_signature(
                candidate_solution
            )

            if signature in seen:
                record("same_as_current" if signature == current_signature else "duplicate_candidate")
                continue

            seen.add(signature)

            evaluation = self.alns.hierarchy.evaluate(candidate_solution)
            hard = evaluation["hard_feasible"]
            if hard:
                evaluation = self.evaluate(candidate_solution)
                hard = evaluation["feasible"]
            elif evaluation.get("time_violation") is None or evaluation["time_violation"] > 15.0:
                if not evaluation.get("structural_feasible", False):
                    record("structural_rejected")
                elif not evaluation.get("relaxed_feasible", False):
                    record("physical_rejected")
                else:
                    record("time_limit_rejected")
                continue

            if (
                not (hard or evaluation.get("relaxed_feasible", False))
                or not evaluation["complete"]
                or not math.isfinite(
                    evaluation["z_total"]
                )
            ):
                record("other_rejected")
                continue

            reward = 0.25

            if hard:

                reward = 1.0

                if self.adaptive_selection:

                    candidate_cost = evaluation["z_total"]

                    if (
                            global_best_cost is not None
                            and candidate_cost < global_best_cost - 1e-8
                    ):
                        reward = 10.0

                    elif (
                            current_cost is not None
                            and candidate_cost < current_cost - 1e-8
                    ):
                        reward = 5.0

            record(
                "hard_generated" if hard else "relaxed_generated",
                reward=reward
            )
            candidates.append({
                "solution": candidate_solution,
                "cost": evaluation["z_total"],
                "hard_feasible": hard,
                "relaxed_feasible": True,
                "complete": True,
                "objective": evaluation,
                "destroy_operator": destroy,
                "repair_operator": repair
            })

        self.last_neighborhood_diagnostics = {
            "counts": counts,
            "by_operator": by_operator,
            "by_q": by_q
        }
        return candidates, attempts

    def intensify(
            self,
            solution,
            iterations,
            iteration,
            time_budget=None
    ):

        if time_budget is not None and time_budget.expired():
            return None

        optimizer = ALNS(
            self.instance,
            self.config,
            self.matrix,
            seed=self.seed + iteration
        )

        result = optimizer.run(
            initial_solution=deepcopy(solution),
            iterations=iterations,
            allow_relaxed=False,
            enable_cross_cluster=True,
            verbose=False,
            time_budget=time_budget

        )

        candidate = result.get(
            "best_solution",
            result.get("solution")
        )

        if candidate is None:
            return None

        evaluation = self.evaluate(candidate)

        if (
            not evaluation["feasible"]
            or not evaluation["complete"]
        ):
            return None

        return {
            "solution": candidate,
            "cost": evaluation["z_total"],
            "objective": evaluation,
            "hard_feasible": True,
            "complete": True
        }

    def run(
        self,
        initial_solution=None,
        max_iterations=None,
        neighborhood_size=None,
        alns_iterations=None,
        early_stopping=None,
        verbose=True,
        diversified_repair=True,
        adaptive_selection=False,
        hybrid_repair=False,
        time_budget=None
    ):


        self.reset()
        self.diversified_repair = diversified_repair
        self.adaptive_selection = adaptive_selection
        self.hybrid_repair = hybrid_repair

        start_time = time.perf_counter()

        def budget_available():
            return (
                    time_budget is None
                    or not time_budget.expired()
            )



        params = self.parameters.copy()
        params["diversified_repair"] = self.diversified_repair
        params["rcl_size"] = self.alns.repair.rcl_size
        params["adaptive_selection"] = self.adaptive_selection
        params["hybrid_repair"] = self.hybrid_repair

        overrides = {
            "max_iterations": max_iterations,
            "neighborhood_size": neighborhood_size,
            "alns_iterations": alns_iterations,
            "early_stopping": early_stopping
        }

        for key, value in overrides.items():

            if value is not None:

                if value < 1:
                    raise ValueError(
                        f"Invalid parameter: {key}"
                    )

                params[key] = value

        current, current_eval = (
            self.initialize_solution(
                initial_solution
            )
        )

        initial = deepcopy(current)

        initial_eval = deepcopy(current_eval)

        initial_cost = current_eval["z_total"]

        current_cost = initial_cost

        best = deepcopy(current)

        best_cost = initial_cost

        best_eval = deepcopy(current_eval)

        stagnation = 0

        history = []

        convergence = [{
            "iteration": 0,
            "best_cost": best_cost,
            "current_cost": current_cost
        }]

        statistics = {
            "generated_candidates": 0,
            "generation_attempts": 0,
            "neighborhood_diagnostics": {},
            "neighborhood_by_q": {},
            "neighborhood_by_operator": {},
            "accepted_moves": 0,
            "improvements": 0,
            "intensifications": 0,
            "no_admissible_candidate": 0,
            "initial_intensifications": 0,
            "kick_attempts": 0,
            "successful_kicks": 0,
            "cross_attempts": 0,
            "vpe_attempts": 0, "vpe_successes": 0, "vpe_intensifications": 0,
            "relaxed_moves": 0
        }

        polished = None

        if budget_available():
            statistics["initial_intensifications"] += 1

            polished = self.intensify(
                current,
                params["alns_iterations"],
                0,
                time_budget=time_budget
            )
        if polished is not None and polished["cost"] < best_cost - 1e-9:
            current = deepcopy(polished["solution"])
            current_cost = best_cost = polished["cost"]
            current_eval = best_eval = polished["objective"]
            best = deepcopy(current)
        vpe = VehiclePairElimination(self.instance, self.config, self.matrix, self.seed)

        def consolidate(solution, iteration):

            if not budget_available():
                return None

            statistics["vpe_attempts"] += 1

            result = bounded_call(time_budget, vpe.run, solution, cancelled={"accepted": False})

            if not result["accepted"]:
                return None

            statistics["vpe_successes"] += 1

            ev = result["objective"]

            candidate = dict(
                solution=result["solution"],
                cost=ev["z_total"],
                objective=ev,
                hard_feasible=True,
                complete=True
            )

            if budget_available():

                statistics["vpe_intensifications"] += 1

                refined = self.intensify(
                    candidate["solution"],
                    params["alns_iterations"],
                    iteration,
                    time_budget=time_budget
                )

                if refined and refined["cost"] < candidate["cost"]:

                    active = lambda sol: sum(
                        bool(
                            p.get_truck_customers()
                            or p.get_drone_customers()
                        )
                        for p in sol.vehicle_pairs
                    )

                    if active(refined["solution"]) <= active(candidate["solution"]):
                        candidate = refined

            return candidate

        merged = consolidate(current, 1)
        if merged:
            current = deepcopy(merged["solution"])
            current_eval = best_eval = merged["objective"]
            current_cost = best_cost = merged["cost"]
            best = deepcopy(current)
        convergence.append(dict(iteration=0, best_cost=best_cost, current_cost=current_cost))
        since_kick = 0
        stop_reason = "max_iterations"

        if verbose:

            print("\n" + "=" * 60)
            print("TS-ALNS OPTIMIZATION")
            print("=" * 60)
            print(f"Initial cost: {initial_cost:.6f}")
            print(f"Parameters: {params}")

        for iteration in range(
            1, params["max_iterations"] + 1
        ):
            if not budget_available():
                stop_reason = "time_budget"
                break

            if (
                    stagnation >= params["early_stopping"]
                    and statistics["kick_attempts"] >= params["max_kicks"]
            ):
                stop_reason = "early_stopping"
                break

            candidates, attempts = (
                self.generate_neighborhood(
                    current,
                    params["neighborhood_size"],
                    global_best_cost=best_cost,
                    stagnation=stagnation,
                    time_budget=time_budget
                )
            )

            diagnostics = self.last_neighborhood_diagnostics
            for reason, count in diagnostics["counts"].items():
                totals = statistics["neighborhood_diagnostics"]
                totals[reason] = totals.get(reason, 0) + count
            for operator, counts in diagnostics["by_operator"].items():
                totals = statistics["neighborhood_by_operator"].setdefault(operator, {})
                for reason, count in counts.items():
                    totals[reason] = totals.get(reason, 0) + count
            for q, counts in diagnostics["by_q"].items():
                totals = statistics["neighborhood_by_q"].setdefault(q, {})

                for reason, count in counts.items():
                    totals[reason] = totals.get(reason, 0) + count

            if (
                    budget_available()
                    and iteration % params["cross_frequency"] == 0
                    and current_eval.get("feasible", False)
                    and len(current.vehicle_pairs) > 1
            ):
                merged = consolidate(current, iteration + 1)
                if merged:
                    merged["vpe"] = True
                    candidates.append(merged)
                if budget_available():

                    statistics["cross_attempts"] += 1

                    cross = bounded_call(time_budget, self.alns.cross_cluster.perturb,
                        current,
                        iteration,
                        force=True, cancelled={"accepted": False}
                    )

                    if cross["accepted"]:

                        ev = self.evaluate(cross["solution"])

                        if ev["feasible"] and ev["complete"]:
                            candidates.append(dict(
                                solution=cross["solution"],
                                cost=ev["z_total"],
                                objective=ev,
                                hard_feasible=True,
                                complete=True
                            ))

            statistics[
                "generated_candidates"
            ] += len(candidates)

            statistics[
                "generation_attempts"
            ] += attempts

            selected = (
                self.neighborhood.select_best_candidate(
                    current_solution=current,
                    candidates=candidates,
                    iteration=iteration,
                    global_best_cost=best_cost,
                    allow_relaxed=True
                )
            )

            improved = False
            accepted = False
            intensified = False

            if selected is None:

                stagnation += 1

                statistics[
                    "no_admissible_candidate"
                ] += 1

            else:

                previous = deepcopy(current)

                # Intensification is triggered only
                # by a new global-best candidate.

                if (
                        budget_available()
                        and selected["hard_feasible"]
                        and not selected.get("vpe")
                        and selected["cost"] < best_cost - 1e-9
                ):

                    statistics[
                        "intensifications"
                    ] += 1

                    refined = self.intensify(
                        selected["solution"],
                        params["alns_iterations"],
                        iteration,
                        time_budget=time_budget
                    )

                    if (
                        refined is not None
                        and refined["cost"]
                        < selected["cost"] - 1e-9
                    ):

                        refined_moves = (
                            self.neighborhood.detect_moves(
                                previous,
                                refined["solution"]
                            )
                        )

                        decision = (
                            self.neighborhood.check_candidate(
                                refined_moves,
                                iteration,
                                refined["cost"],
                                best_cost,
                                True
                            )
                        )

                        if decision["admissible"]:

                            selected = refined

                            intensified = True

                current = deepcopy(
                    selected["solution"]
                )

                current_cost = selected["cost"]

                current_eval = selected["objective"]

                moves = (
                    self.neighborhood.detect_moves(
                        previous,
                        current
                    )
                )

                self.neighborhood.register_accepted_moves(
                    moves,
                    iteration
                )

                statistics[
                    "accepted_moves"
                ] += len(moves)

                accepted = True

                if not selected["hard_feasible"]:
                    statistics["relaxed_moves"] += 1

                if selected["hard_feasible"] and current_cost < best_cost - 1e-9:

                    best = deepcopy(current)

                    best_cost = current_cost

                    best_eval = deepcopy(
                        current_eval
                    )

                    stagnation = 0

                    improved = True

                    statistics["improvements"] += 1

                else:

                    stagnation += 1

            since_kick = 0 if improved else since_kick + 1
            kicked = False
            if (
                    budget_available()
                    and since_kick >= params["kick_threshold"]
                    and statistics["kick_attempts"] < params["max_kicks"]
            ):
                statistics["kick_attempts"] += 1
                since_kick = 0
                q = max(1, round(len(self.instance.customers) * self.rng.uniform(
                    params["kick_ratio_min"], params["kick_ratio_max"])))
                trial = bounded_call(time_budget, self.alns.generate_candidate, deepcopy(best if not current_eval.get("feasible", False) else current),
                    self.rng.choice(["D2", "D3"]), "R2", q, False, cancelled={"success": False})
                if trial.get("success"):
                    ev = self.evaluate(trial["solution"])
                    if (ev["feasible"] and ev["complete"] and math.isfinite(ev["z_total"])
                            and self.solution_signature(trial["solution"]) != self.solution_signature(current)):
                        current = deepcopy(trial["solution"])
                        current_eval, current_cost = ev, ev["z_total"]
                        self.memory.clear()
                        statistics["successful_kicks"] += 1
                        kicked = True
                        if current_cost < best_cost - 1e-9:

                            refined = None

                            if budget_available():
                                statistics["intensifications"] += 1

                                refined = self.intensify(
                                    current,
                                    params["alns_iterations"],
                                    iteration,
                                    time_budget=time_budget
                                )
                            if refined and refined["cost"] < current_cost - 1e-9:
                                current = deepcopy(refined["solution"])
                                current_eval, current_cost = refined["objective"], refined["cost"]
                            best, best_eval, best_cost = deepcopy(current), deepcopy(current_eval), current_cost
                            improved = True
                            statistics["improvements"] += 1
                            stagnation = 0

            history.append({
                "iteration": iteration,
                "candidate_count": len(candidates),
                "accepted": accepted,
                "improved": improved,
                "intensified": intensified,
                "kicked": kicked,
                "current_cost": current_cost,
                "best_cost": best_cost,
                "stagnation": stagnation,
                "tabu_entries": len(
                    self.memory.memory
                )
            })

            convergence.append({
                "iteration": iteration,
                "best_cost": best_cost,
                "current_cost": current_cost
            })

            if verbose:

                print(
                    f"Iteration {iteration:3d} | "
                    f"Candidates: {len(candidates):2d} | "
                    f"Current: {current_cost:.6f} | "
                    f"Best: {best_cost:.6f} | "
                    f"Tabu: {len(self.memory.memory)} | "
                    f"Stagnation: {stagnation}"
                )

            if stagnation >= params["early_stopping"] and statistics["kick_attempts"] >= params["max_kicks"]:

                stop_reason = "early_stopping"

                break

        final_eval = self.evaluate(best)

        elapsed = (
            time.perf_counter() - start_time
        )

        saving = initial_cost - best_cost

        improvement = (
            100 * saving / initial_cost
            if initial_cost > 0
            else 0.0
        )

        result = {
            "algorithm": "TS-ALNS",
            "success": (
                final_eval["feasible"]
                and final_eval["complete"]
            ),
            "feasible": final_eval["feasible"],
            "complete": final_eval["complete"],
            "solution": best,
            "best_solution": best,
            "initial_solution": initial,
            "current_solution": current,
            "initial_objective": initial_eval,
            "objective": final_eval,
            "initial_cost": initial_cost,
            "best_cost": best_cost,
            "final_cost": best_cost,
            "saving": saving,
            "improvement_percent": improvement,
            "iterations": len(history),
            "elapsed_time": elapsed,
            "stop_reason": stop_reason,
            "parameters": params,
            "statistics": statistics,
            "operator_statistics": (
                self.operator_selector.get_statistics()
                if self.adaptive_selection
                else {}
            ),
            "hybrid_statistics": (
                dict(self.alns.repair.hybrid_statistics)
                if self.hybrid_repair
                else {}
            ),
            "tabu_statistics": self.memory.summary(),
            "history": history,
            "convergence_data": convergence
        }

        if verbose:
            self.print_report(result)

        return result

    @staticmethod
    def print_report(result):

        print("\n" + "=" * 60)
        print("TS-ALNS FINAL REPORT")
        print("=" * 60)

        print(f"Success: {result['success']}")
        print(f"Feasible: {result['feasible']}")
        print(f"Complete: {result['complete']}")

        print(
            f"Initial cost: "
            f"{result['initial_cost']:.6f}"
        )

        print(
            f"Final cost: "
            f"{result['final_cost']:.6f}"
        )

        print(
            f"Improvement: "
            f"{result['improvement_percent']:.4f}%"
        )

        print(
            f"Iterations: "
            f"{result['iterations']}"
        )

        print(
            f"Elapsed time: "
            f"{result['elapsed_time']:.4f} seconds"
        )

        print(
            f"Stop reason: "
            f"{result['stop_reason']}"
        )

        print(
            f"Statistics: "
            f"{result['statistics']}"
        )

        print(
            f"Tabu statistics: "
            f"{result['tabu_statistics']}"
        )


# ==========================================
# TESTS
# ==========================================

if __name__ == "__main__":

    from pathlib import Path

    from config import Config
    from data_loader import load_instance
    from distance import DistanceMatrix

    print("\n--- Parameter Tests ---")

    assert TSALNS.get_parameters(8)[
        "max_iterations"
    ] == 60

    assert TSALNS.get_parameters(20)[
        "neighborhood_size"
    ] == 20

    assert TSALNS.get_parameters(30)[
        "max_iterations"
    ] == 90

    assert TSALNS.get_parameters(100)[
        "alns_iterations"
    ] == 200

    assert TSALNS.get_parameters(150)[
        "max_iterations"
    ] == 120

    print("Parameter tests passed!")

    root = Path(__file__).resolve().parents[1]

    config_path = (
        root
        / "DATA"
        / "Parameter Settings"
        / "S_N100"
        / "config_used.json"
    )

    instance_path = (
        root
        / "examples"
        / "deterministic"
        / "small_8c_1v_seed1.json"
    )

    config = Config(config_path)

    instance = load_instance(instance_path)

    matrix = DistanceMatrix(instance)

    optimizer = TSALNS(
        instance,
        config,
        matrix,
        seed=0
    )

    print("\n--- Initialization Test ---")

    solution, evaluation = (
        optimizer.initialize_solution()
    )

    assert evaluation["feasible"]
    assert evaluation["complete"]

    print("Initialization passed!")

    print("\n--- Signature Test ---")

    assert (
        optimizer.solution_signature(solution)
        == optimizer.solution_signature(
            deepcopy(solution)
        )
    )

    print("Signature test passed!")

    print("\n--- Neighborhood Generation Test ---")

    optimizer.alns.configure_mode(False)

    candidates, attempts = (
        optimizer.generate_neighborhood(
            solution,
            neighborhood_size=3
        )
    )

    print(f"Candidates: {len(candidates)}")
    print(f"Attempts: {attempts}")

    assert len(candidates) > 0

    for candidate in candidates:

        assert candidate["hard_feasible"]
        assert candidate["complete"]

    print("Neighborhood generation passed!")

    print("\n--- Integrated TS-ALNS Test ---")

    result = optimizer.run(
        initial_solution=solution,
        max_iterations=3,
        neighborhood_size=3,
        alns_iterations=5,
        early_stopping=3,
        verbose=True
    )

    assert result["success"]
    assert result["feasible"]
    assert result["complete"]

    assert (
        result["final_cost"]
        <= result["initial_cost"] + 1e-9
    )

    assert result["iterations"] <= 3

    assert (
        result["statistics"]["generated_candidates"]
        > 0
    )

    print("Integrated TS-ALNS passed!")

    print("\n--- Convergence Test ---")

    costs = [
        item["best_cost"]

        for item in result["convergence_data"]
    ]

    for previous, current in zip(
        costs, costs[1:]
    ):

        assert current <= previous + 1e-9

    print("Convergence test passed!")

    print("\n--- Final Feasibility Test ---")

    final = optimizer.evaluate(
        result["best_solution"]
    )

    assert final["feasible"]
    assert final["complete"]

    assert abs(
        final["z_total"]
        - result["final_cost"]
    ) < 1e-8

    print("Final feasibility passed!")

    print("\nALL TS-ALNS TESTS PASSED!")
