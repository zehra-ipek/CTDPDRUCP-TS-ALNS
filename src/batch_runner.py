import argparse, csv, hashlib, json, math, time, traceback
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from config import Config
from data_loader import load_instance, load_solution
from distance import DistanceMatrix
from efprc import EFPRC
from objective import ObjectiveCalculator
from aco_alns import ACOALNS
from ts_alns import TSALNS
from pure_aco import PureACO
from pure_alns import PureALNS
from time_budget import TimeBudget

ALGORITHMS = {'pure_aco': PureACO, 'pure_alns': PureALNS, 'aco_alns': ACOALNS, 'ts_alns': TSALNS}
TIME_LIMITS = {
    "small": 120.0,
    "medium": 600.0,
    "large": 1800.0
}


def get_time_limit(args, n):

    mode = getattr(args, "budget_mode", "natural")
    override = getattr(args, "time_limit", None)

    if mode == "natural":

        if override is not None:
            raise ValueError(
                "Time limit requires equal_time mode"
            )

        return None

    if mode != "equal_time":
        raise ValueError("Invalid budget mode")

    if override is not None:

        if not math.isfinite(override) or override <= 0:
            raise ValueError("Invalid time limit")

        return float(override)

    if n <= 20:
        return TIME_LIMITS["small"]

    if n <= 100:
        return TIME_LIMITS["medium"]

    return TIME_LIMITS["large"]
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def json_safe(value):

    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return value

    if isinstance(value, dict):
        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            json_safe(item)
            for item in value
        ]

    return value
def save(p, data):
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(p)
def check(obj, solution):
    e = obj.evaluate(solution)
    if not e['feasible'] or solution.unserved_customers or not math.isfinite(e['z_total']):
        raise ValueError('Incomplete or infeasible solution')
    return e['z_total']
def instance_name(path):

    path = Path(path)

    if path.stem == "scenario_instance":
        return path.parent.name

    return path.stem
def select_instances(args):
    if getattr(args, "instance", None):
        paths = [Path(p) for p in args.instance]
    else:
        paths = sorted(
            Path(args.instances).glob("*.json")
        )

    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("Limit must be positive")
        paths = paths[:args.limit]

    if not paths:
        raise ValueError("No instances found")

    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)

        if path.suffix.lower() != ".json":
            raise ValueError(f"Invalid instance: {path}")

    names = [instance_name(path) for path in paths]

    if len(names) != len(set(names)):
        raise ValueError("Duplicate instance names")

    return paths


def prepare_frozen_solution(
    folder, instance, config, matrix, obj, seed
):
    sp = folder / "frozen_s0.json"
    vp = folder / "frozen_s0_verification.json"

    if sp.exists() or vp.exists():

        if not sp.exists() or not vp.exists():
            raise ValueError(
                "Incomplete frozen S0 checkpoint"
            )

        verification = json.loads(vp.read_text())

        if digest(sp) != verification["sha256"]:
            raise ValueError(
                "Frozen S0 integrity mismatch"
            )

        if verification["seed"] != seed:
            raise ValueError("Frozen S0 seed mismatch")

        frozen = load_solution(sp)
        initial_cost = check(obj, frozen)

        if not math.isclose(
            initial_cost,
            verification["initial_cost"],
            rel_tol=0.0,
            abs_tol=1e-8
        ):
            raise ValueError(
                "Frozen S0 cost mismatch"
            )

        print("Frozen S0 verified", flush=True)

        return frozen, initial_cost, digest(sp)

    start = time.monotonic()

    initial = EFPRC(
        instance, config, matrix, seed=seed
    ).run()

    if not initial["success"]:
        raise RuntimeError("EFPRC failed")

    initial_cost = check(obj, initial["solution"])

    save(sp, asdict(initial["solution"]))

    frozen = load_solution(sp)
    verified_cost = check(obj, frozen)

    if not math.isclose(
        initial_cost,
        verified_cost,
        rel_tol=0.0,
        abs_tol=1e-8
    ):
        raise ValueError("Frozen S0 export mismatch")

    sha = digest(sp)

    verification = {
        "sha256": sha,
        "seed": seed,
        "initial_cost": verified_cost,
        "feasible": True,
        "complete": True,
        "customer_count": len(instance.customers),
        "initialization_seconds": time.monotonic() - start
    }

    save(vp, verification)

    return frozen, verified_cost, sha
def build_result_record(
    name,
    result,
    row,
    s0_sha256,
    solution_sha256,
    run_kwargs
):

    initial_cost = row["initial_cost"]
    final_cost = row["final_cost"]

    saving = initial_cost - final_cost

    improvement = (
        100.0 * saving / initial_cost
        if initial_cost > 0
        else 0.0
    )

    record = {
        "schema_version": 2,

        "row": row,

        "algorithm": name,

        "success": result["success"],
        "feasible": result["feasible"],
        "complete": result["complete"],

        "initial_cost": initial_cost,
        "final_cost": final_cost,
        "saving": saving,
        "improvement_percent": improvement,

        "elapsed_time": result["elapsed_time"],

        "iterations": result.get(
            "iterations",
            result.get("aco_iterations")
        ),

        "stop_reason": result.get("stop_reason"),

        "s0_sha256": s0_sha256,
        "solution_sha256": solution_sha256,

        "run_arguments": {
    key: value
    for key, value in run_kwargs.items()
    if key not in (
        "initial_solution",
        "time_budget"
    )
},

"computational_budget": {
    "mode": row.get("budget_mode", "natural"),
    "limit_seconds": row.get("time_limit_seconds"),
    "actual_seconds": row.get("optimization_seconds"),
    "overshoot_seconds": row.get("overshoot_seconds"),
    "stop_reason": result.get("stop_reason")
},

        "parameters": result.get("parameters"),

        "statistics": result.get("statistics", {}),

        "objective": result.get("objective"),

        "history": result.get("history"),

        "best_history": result.get("best_history"),

        "current_history": result.get("current_history"),

        "convergence_data": result.get(
            "convergence_data"
        )
    }

    optional_fields = (
        "aco_iterations",
        "ant_count",
        "alns_iterations_per_ant",
        "ant_history",
        "timing",
        "initial_objective",
        "initial_clusters",
        "operator_statistics",
        "tabu_statistics",
        "hybrid_statistics",
        "pheromone_statistics",
        "sa_statistics",
        "penalty_statistics",
        "allow_relaxed",
        "current_cost",
        "ants_completed",
        "planned_iterations",
    )

    for key in optional_fields:
        if key in result:
            record[key] = result[key]

    return json_safe(record)
def build_convergence_rows(name, result):

    rows = []

    if name == "aco_alns":

        for item in result["convergence_data"]:

            rows.append({
                "step": item["evaluation_index"],
                "step_type": "evaluation_index",
                "best_cost": item["best_cost"],
                "current_cost": item["current_cost"],
                "aco_iteration": item["aco_iteration"],
                "ant_index": item["ant_index"],
                "alns_iteration": item["alns_iteration"]
            })

    elif name == "ts_alns":

        for item in result["convergence_data"]:

            rows.append({
                "step": item["iteration"],
                "step_type": "ts_iteration",
                "best_cost": item["best_cost"],
                "current_cost": item["current_cost"]
            })

    elif name == "pure_aco":

        rows.append({
            "step": 0,
            "step_type": "aco_iteration",
            "best_cost": result["initial_cost"],
            "current_cost": None
        })

        for i, cost in enumerate(
            result["best_history"], start=1
        ):

            rows.append({
                "step": i,
                "step_type": "aco_iteration",
                "best_cost": cost,
                "current_cost": None
            })

    elif name == "pure_alns":

        best = result["best_history"]
        current = result["current_history"]

        if len(best) != len(current):
            raise ValueError(
                "ALNS history length mismatch"
            )

        for i, cost in enumerate(best):

            rows.append({
                "step": i,
                "step_type": "alns_iteration",
                "best_cost": cost,
                "current_cost": current[i]
            })

    else:
        raise ValueError(f"Unknown algorithm: {name}")

    if not rows:
        raise ValueError("Empty convergence history")

    return json_safe(rows)
def save_convergence(path, name, result):

    rows = build_convergence_rows(name, result)

    fields = [
        "step",
        "step_type",
        "best_cost",
        "current_cost",
        "aco_iteration",
        "ant_index",
        "alns_iteration"
    ]

    tmp = path.with_suffix(path.suffix + ".tmp")

    with tmp.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)

    tmp.replace(path)

    return len(rows)
def verify_checkpoint(
    folder,
    name,
    seed,
    case_name,
    initial_cost,
    s0_sha256,
    obj
):

    rp = folder / (name + "_result.json")
    sol = folder / (name + "_solution.json")
    conv = folder / (name + "_convergence.csv")

    if not rp.exists():
        return None

    old = json.loads(rp.read_text())

    if old["schema_version"] != 2:
        raise ValueError("Checkpoint schema mismatch")

    row = old["row"]

    if (
        row["instance"] != case_name
        or row["seed"] != seed
        or row["algorithm"] != name
        or old["algorithm"] != name
    ):
        raise ValueError("Checkpoint identity mismatch")

    if row["status"] != "success":
        raise ValueError("Checkpoint status mismatch")

    if not all(
        old[key] is True
        for key in ("success", "feasible", "complete")
    ):
        raise ValueError("Checkpoint feasibility mismatch")

    if old["s0_sha256"] != s0_sha256:
        raise ValueError("Checkpoint S0 mismatch")

    if not math.isclose(
        row["initial_cost"],
        initial_cost,
        rel_tol=0.0,
        abs_tol=1e-8
    ):
        raise ValueError("Checkpoint initial cost mismatch")

    if not sol.exists():
        raise ValueError("Checkpoint solution missing")

    if digest(sol) != old["solution_sha256"]:
        raise ValueError("Checkpoint solution integrity mismatch")

    if not conv.exists():
        raise ValueError("Checkpoint convergence missing")

    if old["convergence_file"] != conv.name:
        raise ValueError("Checkpoint convergence name mismatch")

    if digest(conv) != old["convergence_sha256"]:
        raise ValueError("Checkpoint convergence integrity mismatch")

    with conv.open() as f:
        convergence_rows = list(csv.DictReader(f))

    if len(convergence_rows) != old["convergence_rows"]:
        raise ValueError("Checkpoint convergence length mismatch")

    actual_cost = check(obj, load_solution(sol))

    for saved_cost in (
        row["final_cost"],
        old["final_cost"]
    ):
        if not math.isclose(
            actual_cost,
            saved_cost,
            rel_tol=0.0,
            abs_tol=1e-8
        ):
            raise ValueError("Checkpoint final cost mismatch")

    elapsed = row["elapsed_seconds"]

    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Checkpoint runtime invalid")
    vp = folder / (name + "_verification.json")

    if not vp.exists():
        raise ValueError("Verification report missing")

    if old["verification_file"] != vp.name:
        raise ValueError("Verification filename mismatch")

    if digest(vp) != old["verification_sha256"]:
        raise ValueError("Verification integrity mismatch")

    verification = json.loads(vp.read_text())

    if verification["verification_passed"] is not True:
        raise ValueError("Verification failed")

    if verification["solution_sha256"] != digest(sol):
        raise ValueError("Verified solution hash mismatch")

    if (
        verification["algorithm"] != name
        or verification["seed"] != seed
    ):
        raise ValueError("Verification identity mismatch")

    if not math.isclose(
        verification["recalculated_final_cost"],
        actual_cost,
        rel_tol=0.0,
        abs_tol=1e-8
    ):
        raise ValueError("Verification cost mismatch")

    return row
def prepare_batch_manifest(root, args, paths, code):

    if len(args.seeds) != len(set(args.seeds)):
        raise ValueError("Duplicate seeds")

    if len(args.algorithms) != len(set(args.algorithms)):
        raise ValueError("Duplicate algorithms")

    manifest = {
        "schema_version": 2,

        "instances": [
            {
                "name": instance_name(path),
                "path": str(path.resolve()),
                "sha256": digest(path)
            }
            for path in paths
        ],

        "seeds": list(args.seeds),

        "algorithms": list(args.algorithms),

        "quick": args.quick,

        "budget_mode": getattr(
            args, "budget_mode", "natural"
        ),

        "time_limit_override": getattr(
            args, "time_limit", None
        ),

        "default_time_limits": TIME_LIMITS.copy(),

        "config_root": str(
            Path(args.config_root).resolve()
        ),

        "code": code
    }

    path = root / "batch_manifest.json"

    if path.exists():

        previous = json.loads(path.read_text())

        if previous != manifest:
            raise ValueError(
                "Batch manifest mismatch. "
                "Use a new output directory."
            )

        print(
            "Batch manifest verified",
            flush=True
        )

    else:

        if any(root.iterdir()):
            raise ValueError(
                "Output directory is not empty "
                "and has no batch manifest."
            )

        save(path, manifest)

        print(
            "Batch manifest created",
            flush=True
        )

    return manifest
def verify_algorithm_result(
    name,
    result,
    solution_path,
    frozen,
    initial_cost,
    seed,
    instance,
    obj
):

    tolerance = 1e-8

    # 1. Algorithm status

    if not all(
        result[key] is True
        for key in ("success", "feasible", "complete")
    ):
        raise ValueError("Algorithm result is invalid")

    # 2. Frozen initial solution

    initial_unchanged = (
        asdict(result["initial_solution"])
        == asdict(frozen)
    )

    if not initial_unchanged:
        raise ValueError("Initial solution changed")

    if not math.isclose(
        result["initial_cost"],
        initial_cost,
        rel_tol=0.0,
        abs_tol=tolerance
    ):
        raise ValueError("Reported initial cost mismatch")

    # 3. Reload exported solution

    saved_solution = load_solution(solution_path)

    if asdict(saved_solution) != asdict(result["solution"]):
        raise ValueError("Solution export mismatch")

    # 4. Strict objective evaluation

    evaluation = obj.evaluate(
        saved_solution,
        allow_unserved=False
    )

    if not evaluation["feasible"]:
        raise ValueError("Saved solution is infeasible")

    if (
        not evaluation["complete"]
        or saved_solution.unserved_customers
    ):
        raise ValueError("Saved solution is incomplete")

    # 5. Cost verification

    reported_cost = result["final_cost"]

    recalculated_cost = evaluation["z_total"]

    if not math.isfinite(recalculated_cost):
        raise ValueError("Invalid recalculated cost")

    if not math.isclose(
        reported_cost,
        recalculated_cost,
        rel_tol=0.0,
        abs_tol=tolerance
    ):
        raise ValueError("Reported final cost mismatch")

    # 6. Runtime verification

    elapsed = result["elapsed_time"]

    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Invalid runtime")

    # 7. Verification report

    return {
        "schema_version": 2,
        "algorithm": name,
        "seed": seed,
        "customer_count": len(instance.customers),

        "feasible": True,
        "complete": True,
        "initial_solution_unchanged": initial_unchanged,
        "solution_export_verified": True,

        "initial_cost": initial_cost,
        "reported_final_cost": reported_cost,
        "recalculated_final_cost": recalculated_cost,

        "cost_difference": abs(
            reported_cost - recalculated_cost
        ),

        "cost_tolerance": tolerance,

        "cost_components": {
            key: evaluation[key]
            for key in (
                "z_fixed",
                "z_truck",
                "z_drone",
                "z_fail_expected",
                "z_unserved_penalty",
                "z_operational",
                "z_total"
            )
        },

        "total_truck_distance": evaluation[
            "total_truck_distance"
        ],

        "total_drone_energy": evaluation[
            "total_drone_energy"
        ],

        "expected_failures": evaluation[
            "expected_failures"
        ],

        "makespan": evaluation["makespan"],

        "solution_sha256": digest(solution_path),

        "verification_passed": True
    }
def run(args):
    root = Path(args.output); root.mkdir(parents=True, exist_ok=True)
    paths = select_instances(args)
    project_root = Path(__file__).resolve().parent.parent

    code = {
        str(p.relative_to(project_root)): digest(p)
        for folder in ("src", "experiments")
        for p in sorted((project_root / folder).glob("*.py"))
    }
    prepare_batch_manifest(
        root,
        args,
        paths,
        code
    )
    total = len(paths)*len(args.seeds)*len(args.algorithms); done=0; rows=[]; start=time.monotonic()
    def record(row):
        nonlocal done
        rows.append(row); done += 1
        tmp=root/'runs.csv.tmp'
        with tmp.open('w', newline='') as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "instance",
                    "seed",
                    "algorithm",
                    "status",
                    "initial_cost",
                    "final_cost",
                    "elapsed_seconds",
                    "budget_mode",
                    "time_limit_seconds",
                    "optimization_seconds",
                    "overshoot_seconds",
                    "stop_reason",
                    "iterations",
                    "error"
                ]
            )

            w.writeheader()
            w.writerows(rows)
        tmp.replace(root/'runs.csv')
        print(f'[{done}/{total}] {row["instance"]} {row["algorithm"]}: {row["status"]} | session {time.monotonic()-start:.1f}s', flush=True)
    for path in paths:
        case_name = instance_name(path)
        instance=load_instance(path); n=len(instance.customers)
        budget_mode = getattr(
            args, "budget_mode", "natural"
        )

        time_limit = get_time_limit(args, n)
        cfgpath=Path(args.config_root)/('S_N100' if n<=20 else 'M_BASE' if n<=100 else 'L_N400')/'config_used.json'
        for seed in args.seeds:
            folder = root / case_name / f"seed_{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            manifest = {
                "schema_version": 2,
                "instance_name": case_name,
                "customer_count": n,
                "instance_sha256": digest(path),
                "config_name": cfgpath.parent.name,
                "config_sha256": digest(cfgpath),
                "seed": seed,
                "quick": args.quick,
                "budget_mode": budget_mode,
                "time_limit_seconds": time_limit,
                "code": code
            }
            mp=folder/'manifest.json'
            if mp.exists() and json.loads(mp.read_text())!=manifest: raise ValueError(f'Checkpoint mismatch: {folder}; use new output directory')
            save(mp,manifest)
            config = Config(cfgpath)
            save(folder/'config_effective.json',config.data)
            matrix=DistanceMatrix(instance); obj=ObjectiveCalculator(instance,config,matrix)
            frozen, initial_cost, sha = prepare_frozen_solution(
                folder,
                instance,
                config,
                matrix,
                obj,
                seed
            )
            for name in args.algorithms:
                row = dict(
                    instance=case_name,
                    seed=seed,
                    algorithm=name,
                    status="failed",
                    initial_cost=initial_cost,
                    final_cost="",
                    elapsed_seconds="",
                    budget_mode=budget_mode,
                    time_limit_seconds=time_limit,
                    optimization_seconds="",
                    overshoot_seconds="",
                    stop_reason="",
                    iterations="",
                    error=""
                )
                rp=folder/(name+'_result.json'); sol=folder/(name+'_solution.json')
                try:
                    if rp.exists():
                        verified_row = verify_checkpoint(
                            folder=folder,
                            name=name,
                            seed=seed,
                            case_name=case_name,
                            initial_cost=initial_cost,
                            s0_sha256=sha,
                            obj=obj
                        )

                        print(
                            f"RESUME {case_name} "
                            f"seed={seed} {name} "
                            f"| Checkpoint verified",
                            flush=True
                        )

                        record(verified_row)

                        continue

                    print(f'START {path.stem} seed={seed} {name}',flush=True)
                    kw={'initial_solution':deepcopy(frozen),'verbose':True}
                    if args.quick:
                        kw.update({'iterations':1,'ant_count':1} if name=='pure_aco' else {'iterations':5} if name=='pure_alns' else {'aco_iterations':1,'ant_count':1,'alns_iterations':5} if name=='aco_alns' else {'max_iterations':3,'neighborhood_size':3,'alns_iterations':5})
                    elif name=='pure_alns': kw['iterations']=config.data['alns']['iterations']
                    optimizer = ALGORITHMS[name](
                        instance,
                        deepcopy(config),
                        matrix,
                        seed=seed
                    )

                    budget = TimeBudget(time_limit)

                    kw["time_budget"] = budget

                    result = optimizer.run(**kw)

                    actual_seconds = budget.elapsed()

                    overshoot_seconds = (
                        max(0.0, actual_seconds - time_limit)
                        if time_limit is not None
                        else None
                    )

                    row.update(
                        optimization_seconds=actual_seconds,
                        overshoot_seconds=overshoot_seconds,
                        stop_reason=result.get("stop_reason"),
                        iterations=result.get(
                            "iterations",
                            result.get("aco_iterations")
                        )
                    )
                    if not result['success'] or asdict(result['initial_solution'])!=asdict(frozen): raise ValueError('Algorithm failed or changed S0')
                    cost=check(obj,result['solution'])
                    row.update(status='success',final_cost=cost,elapsed_seconds=result['elapsed_time'])
                    save(
                        sol,
                        asdict(result["solution"])
                    )
                    verification = verify_algorithm_result(
                        name=name,
                        result=result,
                        solution_path=sol,
                        frozen=frozen,
                        initial_cost=initial_cost,
                        seed=seed,
                        instance=instance,
                        obj=obj
                    )

                    verification_path = (
                        folder / (name + "_verification.json")
                    )

                    save(
                        verification_path,
                        verification
                    )

                    print(
                        f"VERIFIED {case_name} "
                        f"seed={seed} {name}",
                        flush=True
                    )

                    result_record = build_result_record(
                        name=name,
                        result=result,
                        row=row,
                        s0_sha256=sha,
                        solution_sha256=digest(sol),
                        run_kwargs=kw
                    )

                    convergence_path = (
                            folder / (name + "_convergence.csv")
                    )

                    convergence_count = save_convergence(
                        convergence_path,
                        name,
                        result
                    )

                    result_record["convergence_file"] = (
                        convergence_path.name
                    )

                    result_record["convergence_sha256"] = (
                        digest(convergence_path)
                    )

                    result_record["convergence_rows"] = (
                        convergence_count
                    )
                    result_record["verification_file"] = (
                        verification_path.name
                    )

                    result_record["verification_sha256"] = (
                        digest(verification_path)
                    )

                    save(rp, result_record)
                except Exception as e:
                    row.update(
                        status="failed",
                        final_cost="",
                        elapsed_seconds="",
                        error=str(e)
                    ); (folder/(name+'_error.txt')).write_text(traceback.format_exc())
                record(row)
    return rows
if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="CTDPDRUCP Batch Experiment Runner"
    )

    group = p.add_mutually_exclusive_group()

    group.add_argument(
        "--instances",
        default="examples/deterministic"
    )

    group.add_argument(
        "--instance",
        nargs="+",
        help="Explicit JSON instance paths"
    )

    p.add_argument(
        "--config-root",
        default="DATA/Parameter Settings"
    )

    p.add_argument("--output", required=True)

    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0]
    )

    p.add_argument(
        "--algorithms",
        choices=ALGORITHMS,
        nargs="+",
        default=list(ALGORITHMS)
    )

    p.add_argument("--limit", type=int)
    p.add_argument("--quick", action="store_true")
    p.add_argument(
        "--budget-mode",
        choices=["natural", "equal_time"],
        default="natural",
        help="Computational budget policy"
    )

    p.add_argument(
        "--time-limit",
        type=float,
        default=None,
        help="Override optimization time limit in seconds"
    )

    a = p.parse_args()
    if a.time_limit is not None:

        if a.budget_mode != "equal_time":
            p.error(
                "--time-limit requires "
                "--budget-mode equal_time"
            )

        if (
                not math.isfinite(a.time_limit)
                or a.time_limit <= 0
        ):
            p.error(
                "--time-limit must be positive and finite"
            )
    rows = run(a)

    raise SystemExit(
        any(r["status"] != "success" for r in rows)
    )