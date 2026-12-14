import argparse
import csv
import json
import math
import time

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from config import Config
from data_loader import load_instance, load_solution
from distance import DistanceMatrix
from efprc import EFPRC
from objective import ObjectiveCalculator
from ts_alns import TSALNS

from shared_pilot import digest, save


# ==================================================
# 1. Experiment paths
# ==================================================

DATA_ROOT = Path(
    "DATA/Robustness Under Heterogeneous Uncertainty"
)

CONFIG_ROOT = Path("DATA/Parameter Settings")

OUTPUT_ROOT = Path(
    "DATA/TS_ALNS_Refinement/E2_Validation"
)

CASES = {
    "20c_seed1": ("small", "small_20c_2v_seed1"),
    "20c_seed2": ("small", "small_20c_2v_seed2"),
    "20c_seed3": ("small", "small_20c_2v_seed3"),
    "10c_seed1": ("small", "small_10c_1v_seed1"),
    "30c_seed1": ("medium", "medium_30c_2v_seed1"),
    "150c_seed1": ("large", "large_150c_9v_seed1"),
}

CONFIGS = {
    "small": "S_N100",
    "medium": "M_BASE",
    "large": "L_N400",
}


# ==================================================
# 2. Solution validation
# ==================================================

def validate_solution(objective, solution):

    evaluation = objective.evaluate(solution)

    if not evaluation["feasible"]:
        raise ValueError("Infeasible solution")

    if not evaluation["complete"]:
        raise ValueError("Incomplete solution")

    cost = evaluation["z_total"]

    if not math.isfinite(cost):
        raise ValueError("Invalid objective cost")

    return cost


# ==================================================
# 3. Paired experiment
# ==================================================

def run_case(case_name, seed=0, quick=False):

    size, instance_name = CASES[case_name]

    instance_path = (
        DATA_ROOT
        / f"experiment4_{size}"
        / "alpha"
        / instance_name
        / "scenario_instance.json"
    )

    config_path = (
        CONFIG_ROOT
        / CONFIGS[size]
        / "config_used.json"
    )

    output = (
        OUTPUT_ROOT
        / ("quick" if quick else "full")
        / case_name
        / f"seed_{seed}"
    )

    output.mkdir(parents=True, exist_ok=True)

    instance = load_instance(instance_path)
    config = Config(config_path)
    matrix = DistanceMatrix(instance)

    objective = ObjectiveCalculator(
        instance, config, matrix
    )

    root = Path(__file__).resolve().parent.parent

    identity = {
        "case": case_name,
        "seed": seed,
        "quick": quick,
        "instance_sha256": digest(instance_path),
        "config_sha256": digest(config_path),
        "source_sha256": {
            str(p.relative_to(root)): digest(p)
            for folder in ("src", "experiments")
            for p in sorted((root / folder).glob("*.py"))
        }
    }

    checkpoint_path = output / "checkpoint.json"
    frozen_path = output / "frozen_s0.json"

    # ----------------------------------------------
    # 4. Frozen initial solution
    # ----------------------------------------------

    if checkpoint_path.exists():

        state = json.loads(
            checkpoint_path.read_text()
        )

        if state["identity"] != identity:
            raise ValueError(
                "Checkpoint inputs or source changed"
            )

        if state["s0_sha256"] != digest(frozen_path):
            raise ValueError("Frozen solution changed")

    else:

        print("\nCreating frozen initial solution...")

        start = time.perf_counter()

        if case_name == "20c_seed1" and seed == 0:

            original = Path(
                "DATA/TS_ALNS_Refinement/"
                "20c_seed1_full/frozen_s0.json"
            )

            frozen = load_solution(original)

        else:

            initial = EFPRC(
                instance,
                config,
                matrix,
                seed=seed
            ).run()

            if not initial["success"]:
                raise RuntimeError("EFPRC failed")

            frozen = initial["solution"]

        validate_solution(objective, frozen)

        save(frozen_path, asdict(frozen))

        state = {
            "identity": identity,
            "s0_sha256": digest(frozen_path),
            "initialization_seconds": (
                time.perf_counter() - start
            ),
            "completed": {}
        }

        save(checkpoint_path, state)

    frozen = load_solution(frozen_path)

    initial_cost = validate_solution(
        objective, frozen
    )

    rows = []

    # ----------------------------------------------
    # 5. E1 and E2
    # ----------------------------------------------

    for name, enabled in [
        ("E1", False),
        ("E2", True)
    ]:

        solution_path = output / f"{name}_solution.json"
        result_path = output / f"{name}_results.json"

        if name in state["completed"]:

            entry = state["completed"][name]

            if digest(solution_path) != entry["solution_sha256"]:
                raise ValueError("Saved solution changed")

            if digest(result_path) != entry["result_sha256"]:
                raise ValueError("Saved results changed")

            record = json.loads(result_path.read_text())

            print(f"{name} restored from checkpoint")

        else:

            print("\n" + "=" * 60)
            print(f"STARTING {case_name} - {name}")
            print("=" * 60)

            optimizer = TSALNS(
                instance,
                config,
                matrix,
                seed=seed
            )

            kwargs = {
                "initial_solution": deepcopy(frozen),
                "diversified_repair": enabled,
                "verbose": True
            }

            if quick:
                kwargs.update({
                    "max_iterations": 3,
                    "neighborhood_size": 3,
                    "alns_iterations": 5
                })

            result = optimizer.run(**kwargs)

            if not all(
                result[k]
                for k in ("success", "feasible", "complete")
            ):
                raise RuntimeError(f"{name} failed")

            if asdict(result["initial_solution"]) != asdict(frozen):
                raise ValueError("Initial solution changed")

            if abs(result["initial_cost"] - initial_cost) > 1e-8:
                raise ValueError("Initial cost mismatch")

            cost = validate_solution(
                objective,
                result["solution"]
            )

            if abs(cost - result["final_cost"]) > 1e-8:
                raise ValueError("Final cost mismatch")

            record = {
                "case": case_name,
                "instance": instance_name,
                "algorithm": name,
                "seed": seed,
                "quick": quick,
                "diversified_repair": enabled
            }

            for key in [
                "initial_cost",
                "final_cost",
                "elapsed_time",
                "iterations",
                "success",
                "feasible",
                "complete",
                "stop_reason",
                "parameters",
                "statistics",
                "convergence_data",
                "history",
                "tabu_statistics"
            ]:
                record[key] = result[key]

            save(solution_path, asdict(result["solution"]))
            save(result_path, record)

        # ------------------------------------------
        # 6. Saved solution verification
        # ------------------------------------------

        saved_solution = load_solution(solution_path)

        saved_cost = validate_solution(
            objective, saved_solution
        )

        if abs(saved_cost - record["final_cost"]) > 1e-8:
            raise ValueError("Saved cost mismatch")

        if abs(record["initial_cost"] - initial_cost) > 1e-8:
            raise ValueError("Saved initial cost mismatch")

        state["completed"][name] = {
            "solution_sha256": digest(solution_path),
            "result_sha256": digest(result_path)
        }

        save(checkpoint_path, state)

        stats = record["statistics"]

        generated = stats["generated_candidates"]
        attempts = stats["generation_attempts"]

        rate = (
            100 * generated / attempts
            if attempts else 0
        )

        row = {
            "case": case_name,
            "seed": seed,
            "algorithm": name,
            "initial_cost": record["initial_cost"],
            "final_cost": record["final_cost"],
            "elapsed_seconds": record["elapsed_time"],
            "iterations": record["iterations"],
            "generated_candidates": generated,
            "generation_attempts": attempts,
            "candidate_rate": rate,
            "successful_kicks": stats["successful_kicks"],
            "feasible": record["feasible"],
            "complete": record["complete"]
        }

        rows.append(row)

    # ----------------------------------------------
    # 7. Paired comparison
    # ----------------------------------------------

    e1, e2 = rows

    comparison = {
        "case": case_name,
        "seed": seed,
        "quick": quick,
        "results": rows,
        "cost_improvement_percent": (
            100
            * (e1["final_cost"] - e2["final_cost"])
            / e1["final_cost"]
            if e1["final_cost"] else None
        ),
        "speedup": (
            e1["elapsed_seconds"]
            / e2["elapsed_seconds"]
            if e2["elapsed_seconds"] else None
        )
    }

    save(output / "comparison.json", comparison)

    csv_path = output / "comparison.csv"

    with csv_path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nPAIRED COMPARISON COMPLETED")
    print(json.dumps(comparison, indent=2))

    return comparison


# ==================================================
# 8. Command line interface
# ==================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--case",
        choices=list(CASES),
        required=True
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0
    )

    parser.add_argument(
        "--quick",
        action="store_true"
    )

    args = parser.parse_args()

    run_case(
        case_name=args.case,
        seed=args.seed,
        quick=args.quick
    )
