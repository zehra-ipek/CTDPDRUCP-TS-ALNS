
import argparse
import csv
import json
import math
import time

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from statistics import mean, pstdev

from config import Config
from data_loader import load_instance, load_solution
from distance import DistanceMatrix
from objective import ObjectiveCalculator

from scenario_generator import generate_profile, PROFILES
from monte_carlo import run_trials
from stochastic_metrics import summarize

from batch_runner import (
    ALGORITHMS,
    digest,
    save,
    json_safe,
    prepare_frozen_solution,
    verify_algorithm_result,
    verify_checkpoint,
    build_result_record,
    save_convergence,
)


PROFILE_MAP = {
    f"S{i}": profile
    for i, profile in enumerate(PROFILES)
}

NAMES = ("aco_alns", "ts_alns")


def read_json(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    if not rows:
        return

    tmp = path.with_suffix(".csv.tmp")

    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    tmp.replace(path)


def freeze_json(path, data):
    data = json_safe(data)

    if path.exists():
        if read_json(path) != data:
            raise ValueError(
                f"Checkpoint mismatch: {path}"
            )
    else:
        save(path, data)


def prepare_manifest(args, root):
    project = Path(__file__).resolve().parent.parent

    code = {
        str(p.relative_to(project)): digest(p)
        for folder in ("src", "experiments")
        for p in sorted(
            (project / folder).glob("*.py")
        )
    }

    manifest = {
        "schema_version": 1,
        "instance_sha256": digest(args.instance),
        "config_sha256": digest(args.config),
        "optimization_seed": args.seed,
        "profile_seed": args.profile_seed,
        "mc_seed": args.mc_seed,
        "trials": args.trials,
        "profiles": args.profiles,
        "quick": args.quick,
        "reactive": True,
        "code": code,
    }

    path = root / "manifest.json"

    if not path.exists() and any(root.iterdir()):
        raise ValueError(
            "Output directory is not empty."
        )

    freeze_json(path, manifest)


def optimize_plan(
    name, scenario, config, matrix,
    folder, frozen, initial_cost,
    sha, args, profile_id
):
    obj = ObjectiveCalculator(
        scenario, config, matrix
    )

    solution_path = folder / f"{name}_solution.json"
    result_path = folder / f"{name}_result.json"

    row = verify_checkpoint(
        folder=folder,
        name=name,
        seed=args.seed,
        case_name=profile_id,
        initial_cost=initial_cost,
        s0_sha256=sha,
        obj=obj,
    )

    if row is not None:
        print(
            f"RESUME {profile_id} {name}: verified",
            flush=True
        )
        return load_solution(solution_path), row

    kwargs = {
        "initial_solution": deepcopy(frozen),
        "verbose": True,
    }

    if args.quick:
        if name == "aco_alns":
            kwargs.update(
                aco_iterations=1,
                ant_count=1,
                alns_iterations=5
            )
        else:
            kwargs.update(
                max_iterations=3,
                neighborhood_size=3,
                alns_iterations=5
            )

    print(
        f"OPTIMIZING {profile_id} {name}",
        flush=True
    )

    result = ALGORITHMS[name](
        scenario,
        deepcopy(config),
        matrix,
        seed=args.seed
    ).run(**kwargs)

    save(
        solution_path,
        asdict(result["solution"])
    )

    verification = verify_algorithm_result(
        name=name,
        result=result,
        solution_path=solution_path,
        frozen=frozen,
        initial_cost=initial_cost,
        seed=args.seed,
        instance=scenario,
        obj=obj,
    )

    verification_path = (
        folder / f"{name}_verification.json"
    )

    save(verification_path, verification)

    row = {
        "instance": profile_id,
        "seed": args.seed,
        "algorithm": name,
        "status": "success",
        "initial_cost": initial_cost,
        "final_cost": verification[
            "recalculated_final_cost"
        ],
        "elapsed_seconds": result["elapsed_time"],
        "error": "",
    }

    record = build_result_record(
        name,
        result,
        row,
        sha,
        digest(solution_path),
        kwargs
    )

    convergence_path = (
        folder / f"{name}_convergence.csv"
    )

    record["convergence_rows"] = save_convergence(
        convergence_path, name, result
    )

    record.update(
        convergence_file=convergence_path.name,
        convergence_sha256=digest(convergence_path),
        verification_file=verification_path.name,
        verification_sha256=digest(verification_path)
    )

    save(result_path, record)

    print(
        f"VERIFIED {profile_id} {name}",
        flush=True
    )

    return load_solution(solution_path), row


def simulate(
    name, scenario, config, matrix,
    solution, folder, args
):
    path = folder / f"{name}_mc.json"

    identity = {
        "solution_sha256": digest(
            folder / f"{name}_solution.json"
        ),
        "trials": args.trials,
        "seed": args.mc_seed,
        "reactive": True,
    }

    if path.exists():
        record = read_json(path)

        if record["identity"] != identity:
            raise ValueError(
                "Monte Carlo checkpoint mismatch"
            )

        rows = record["rows"]

        print(
            f"RESUME MC {name}",
            flush=True
        )

    else:
        print(
            f"MONTE CARLO {name}: "
            f"{args.trials} trials",
            flush=True
        )

        rows = run_trials(
            scenario,
            config,
            matrix,
            solution,
            trials=args.trials,
            seed=args.mc_seed,
            reactive=True
        )

        save(path, json_safe({
            "identity": identity,
            "rows": rows
        }))

    if len(rows) != args.trials:
        raise ValueError("Invalid trial count")

    if [r["trial"] for r in rows] != list(
        range(args.trials)
    ):
        raise ValueError("Invalid trial sequence")

    if any(
        r["seed"] != args.mc_seed
        or r["reactive"] is not True
        for r in rows
    ):
        raise ValueError("Invalid MC trial identity")

    write_csv(
        folder / f"{name}_trials.csv",
        rows
    )

    return rows


def extended_summary(rows, planning, profile_id, name):
    summary = summarize(rows)

    valid = [
        r for r in rows
        if r["success"]
        and r["total_cost"] is not None
    ]

    return {
        "profile": profile_id,
        "algorithm": name,
        "offline_initial_cost": planning["initial_cost"],
        "offline_final_cost": planning["final_cost"],
        "offline_seconds": planning["elapsed_seconds"],
        **summary,
        "mean_recourse_cost": (
            mean(r["recourse_cost"] for r in valid)
            if valid else None
        ),
        "mean_truck_cost": (
            mean(r["truck_cost"] for r in valid)
            if valid else None
        ),
        "mean_drone_cost": (
            mean(r["drone_cost"] for r in valid)
            if valid else None
        ),
        "mean_replans": mean(
            r["replans"] for r in rows
        ),
        "mc_total_seconds": sum(
            r["elapsed_seconds"] for r in rows
        ),
    }


def paired_comparison(rows_a, rows_b, profile_id):
    pairs = []

    for a, b in zip(rows_a, rows_b, strict=True):
        if a["trial"] != b["trial"]:
            raise ValueError("Unpaired trials")

        valid = (
            a["success"]
            and b["success"]
            and a["total_cost"] is not None
            and b["total_cost"] is not None
        )

        pairs.append({
            "trial": a["trial"],
            "aco_success": a["success"],
            "ts_success": b["success"],
            "aco_cost": a["total_cost"],
            "ts_cost": b["total_cost"],
            "paired_complete": valid,
            "difference_ts_minus_aco": (
                b["total_cost"] - a["total_cost"]
                if valid else None
            ),
        })

    differences = [
        p["difference_ts_minus_aco"]
        for p in pairs
        if p["paired_complete"]
    ]

    tolerance = 1e-8

    summary = {
        "profile": profile_id,
        "total_pairs": len(pairs),
        "complete_pairs": len(differences),
        "incomplete_pairs": (
            len(pairs) - len(differences)
        ),
        "mean_paired_difference": (
            mean(differences)
            if differences else None
        ),
        "std_paired_difference": (
            pstdev(differences)
            if differences else None
        ),
        "ts_wins": sum(
            d < -tolerance for d in differences
        ),
        "aco_wins": sum(
            d > tolerance for d in differences
        ),
        "ties": sum(
            abs(d) <= tolerance
            for d in differences
        ),
    }

    return pairs, summary


def run(args):
    if args.trials < 1:
        raise ValueError("Trials must be positive")

    if len(args.profiles) != len(set(args.profiles)):
        raise ValueError("Duplicate profiles")

    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)

    prepare_manifest(args, root)

    instance = load_instance(args.instance)

    all_summaries = []
    all_comparisons = []

    start = time.perf_counter()

    for profile_id in args.profiles:
        profile = PROFILE_MAP[profile_id]

        print(
            f"\n{'=' * 60}\n"
            f"{profile_id}: {profile}\n"
            f"{'=' * 60}",
            flush=True
        )

        folder = root / profile_id
        folder.mkdir(exist_ok=True)

        scenario = generate_profile(
            instance,
            profile,
            args.profile_seed
        )

        config = Config(args.config)
        config.data["deterministic"] = False
        config.data["disable_probability_operators"] = False

        freeze_json(
            folder / "config_effective.json",
            config.data
        )

        freeze_json(
            folder / "scenario_instance.json",
            asdict(scenario)
        )

        matrix = DistanceMatrix(scenario)

        obj = ObjectiveCalculator(
            scenario, config, matrix
        )

        frozen, initial_cost, sha = (
            prepare_frozen_solution(
                folder,
                scenario,
                config,
                matrix,
                obj,
                args.seed
            )
        )

        mc_results = {}
        profile_summaries = []

        for name in NAMES:
            solution, planning = optimize_plan(
                name,
                scenario,
                config,
                matrix,
                folder,
                frozen,
                initial_cost,
                sha,
                args,
                profile_id
            )

            rows = simulate(
                name,
                scenario,
                config,
                matrix,
                solution,
                folder,
                args
            )

            mc_results[name] = rows

            summary = extended_summary(
                rows, planning, profile_id, name
            )

            profile_summaries.append(summary)
            all_summaries.append(summary)

            save(
                folder / f"{name}_summary.json",
                json_safe(summary)
            )

        pairs, comparison = paired_comparison(
            mc_results["aco_alns"],
            mc_results["ts_alns"],
            profile_id
        )

        write_csv(
            folder / "paired_trials.csv",
            pairs
        )

        save(
            folder / "paired_comparison.json",
            json_safe(comparison)
        )

        all_comparisons.append(comparison)

        write_csv(
            folder / "summary.csv",
            profile_summaries
        )

        write_csv(
            root / "summary.csv",
            all_summaries
        )

        write_csv(
            root / "paired_comparison.csv",
            all_comparisons
        )

        print(
            f"COMPLETED {profile_id}",
            flush=True
        )

    print(
        f"\nTOTAL SESSION TIME: "
        f"{time.perf_counter() - start:.2f}s",
        flush=True
    )

    print(
        json.dumps(
            json_safe(all_comparisons),
            indent=2
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Paired Stochastic Decision Gate"
    )

    parser.add_argument("--instance", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--profile-seed", type=int, default=0)
    parser.add_argument("--mc-seed", type=int, default=0)
    parser.add_argument("--trials", type=int, default=100)

    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=list(PROFILE_MAP),
        default=list(PROFILE_MAP)
    )

    parser.add_argument(
        "--quick",
        action="store_true"
    )

    run(parser.parse_args())
