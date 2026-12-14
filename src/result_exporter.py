
import csv
import json
import math
import platform
import sys

from copy import deepcopy
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path


class ResultExporter:

    def __init__(self, output_root=None):

        if output_root is None:

            output_root = (
                Path(__file__).resolve().parent.parent
                / "RESULTS"
            )

        self.output_root = Path(output_root)

        self.output_root.mkdir(
            parents=True,
            exist_ok=True
        )

    # ==============================================
    # 1. JSON-compatible conversion
    # ==============================================

    def make_serializable(self, value):

        if is_dataclass(value):

            return self.make_serializable(
                asdict(value)
            )

        if isinstance(value, dict):

            return {
                str(key): self.make_serializable(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple)):

            return [
                self.make_serializable(item)
                for item in value
            ]

        if isinstance(value, set):

            return [
                self.make_serializable(item)
                for item in sorted(value, key=str)
            ]

        if isinstance(value, Path):

            return str(value)

        if isinstance(value, float):

            if not math.isfinite(value):

                return None

        if value is None or isinstance(
            value, (str, int, float, bool)
        ):

            return value

        raise TypeError(
            f"Unsupported type: {type(value)}"
        )

    # ==============================================
    # 2. JSON writer
    # ==============================================

    def write_json(self, path, data):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.make_serializable(data),
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False
            )

        return path

    # ==============================================
    # 3. CSV writer
    # ==============================================

    def write_csv(self, path, rows):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        rows = self.make_serializable(rows)

        if not rows:

            path.write_text(
                "",
                encoding="utf-8"
            )

            return path

        fieldnames = list(
            dict.fromkeys(
                key
                for row in rows
                for key in row
            )
        )

        with path.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()

            for row in rows:

                converted = {}

                for key, value in row.items():

                    if isinstance(
                        value, (dict, list)
                    ):

                        converted[key] = json.dumps(
                            value,
                            ensure_ascii=False,
                            allow_nan=False
                        )

                    else:

                        converted[key] = value

                writer.writerow(converted)

        return path

    # ==============================================
    # 4. Create experiment directory
    # ==============================================

    def create_experiment_directory(
        self,
        algorithm,
        experiment_name
    ):

        algorithm = algorithm.replace("-", "_")

        for name in (algorithm, experiment_name):

            if (
                not name
                or name in (".", "..")
                or "/" in name
                or "\\" in name
            ):

                raise ValueError(
                    f"Invalid directory name: {name}"
                )

        parent = self.output_root / algorithm

        parent.mkdir(
            parents=True,
            exist_ok=True
        )

        directory = parent / experiment_name

        counter = 1

        while directory.exists():

            directory = parent / (
                f"{experiment_name}_{counter:03d}"
            )

            counter += 1

        directory.mkdir()

        return directory

    # ==============================================
    # 5. Environment information
    # ==============================================

    def get_environment_information(self):

        return {

            "timestamp_utc": (
                datetime.now(timezone.utc).isoformat()
            ),

            "python_version": (
                platform.python_version()
            ),

            "python_implementation": (
                platform.python_implementation()
            ),

            "python_executable": sys.executable,

            "operating_system": platform.system(),

            "os_release": platform.release(),

            "machine": platform.machine(),

            "processor": platform.processor(),

            "platform": platform.platform()
        }

    # ==============================================
    # 6. Solution representation
    # ==============================================

    def serialize_solution(self, solution):

        pairs = []

        for pair in solution.vehicle_pairs:

            sorties = []

            for sortie in pair.sorties:

                sorties.append({

                    "sortie_index": (
                        sortie.sortie_index
                    ),

                    "launch_node": (
                        sortie.launch_node
                    ),

                    "recovery_node": (
                        sortie.recovery_node
                    ),

                    "customers": list(
                        sortie.customers
                    ),

                    "route": sortie.get_route()
                })

            pairs.append({

                "pair_id": pair.pair_id,

                "truck_route": list(
                    pair.truck_route
                ),

                "truck_customers": (
                    pair.get_truck_customers()
                ),

                "drone_customers": (
                    pair.get_drone_customers()
                ),

                "sorties": sorties
            })

        return {

            "vehicle_pairs": pairs,

            "all_customers": sorted(
                solution.get_served_customers()
            ),

            "unserved_customers": list(
                solution.unserved_customers
            )
        }

    # ==============================================
    # 7. Instance representation
    # ==============================================

    def serialize_instance(self, instance):

        return {

            "depot": asdict(instance.depot),

            "customers": [
                asdict(customer)
                for customer in instance.customers
            ],

            "trucks": [
                asdict(truck)
                for truck in instance.trucks
            ],

            "drones": [
                asdict(drone)
                for drone in instance.drones
            ],

            "vehicle_pair_count": (
                instance.vehicle_pair_count
            ),

            "truck_distance_scale": (
                instance.truck_distance_scale
            ),

            "drone_distance_scale": (
                instance.drone_distance_scale
            )
        }

    # ==============================================
    # 8. Cost breakdown
    # ==============================================

    def get_cost_breakdown(self, objective):

        keys = (

            "z_fixed",

            "z_truck",

            "z_drone",

            "z_fail_expected",

            "z_tw_penalty",

            "z_unserved_penalty",

            "z_operational",

            "z_total"
        )

        return {
            key: objective.get(key)
            for key in keys
        }

    # ==============================================
    # 9. Experiment summary
    # ==============================================

    def create_summary(
        self,
        result,
        instance,
        instance_name,
        seed
    ):

        objective = result["objective"]

        solution = result["best_solution"]

        return {

            "algorithm": result["algorithm"],

            "instance_name": instance_name,

            "seed": seed,

            "customer_count": (
                instance.customer_count
            ),

            "vehicle_pair_count": (
                instance.vehicle_pair_count
            ),

            "success": result["success"],

            "feasible": result["feasible"],

            "complete": result["complete"],

            "initial_cost": result["initial_cost"],

            "final_cost": result["final_cost"],

            "saving": result["saving"],

            "improvement_percent": (
                result["improvement_percent"]
            ),

            "fixed_cost": objective.get(
                "z_fixed"
            ),

            "truck_cost": objective.get(
                "z_truck"
            ),

            "drone_cost": objective.get(
                "z_drone"
            ),

            "expected_failure_cost": objective.get(
                "z_fail_expected"
            ),

            "time_window_penalty": objective.get(
                "z_tw_penalty"
            ),

            "truck_distance_km": objective.get(
                "total_truck_distance"
            ),

            "drone_energy_wh": objective.get(
                "total_drone_energy"
            ),

            "makespan_minutes": objective.get(
                "makespan"
            ),

            "expected_failures": objective.get(
                "expected_failures"
            ),

            "served_customers": len(
                solution.get_served_customers()
            ),

            "unserved_customers": len(
                solution.unserved_customers
            ),

            "constraint_violations": (
                objective["feasibility"]
                ["violation_count"]
            ),

            "aco_iterations": result.get(
                "aco_iterations"
            ),

            "ant_count": result.get(
                "ant_count"
            ),

            "alns_iterations_per_ant": result.get(
                "alns_iterations_per_ant"
            ),

            "total_alns_iterations": (
                result.get("statistics", {}).get(
                    "total_alns_iterations"
                )
            ),

            "ts_iterations": result.get(
                "ts_iterations"
            ),

            "elapsed_time_seconds": (
                result["elapsed_time"]
            ),

            "stop_reason": result.get(
                "stop_reason"
            )
        }

    # ==============================================
    # 10. Customer service report
    # ==============================================

    def create_customer_service_report(
        self,
        result,
        instance
    ):

        solution = result["best_solution"]

        objective = result["objective"]

        timelines = (
            objective["feasibility"]
            .get("timelines", {})
        )

        customer_map = {

            customer.customer_id: customer

            for customer in instance.customers
        }

        rows = []

        for pair in solution.vehicle_pairs:

            timeline = timelines.get(
                pair.pair_id, {}
            )

            arrivals = timeline.get(
                "customer_arrivals", {}
            )

            for customer_id in (
                pair.get_truck_customers()
            ):

                customer = customer_map[
                    customer_id
                ]

                rows.append({

                    "customer_id": customer_id,

                    "pair_id": pair.pair_id,

                    "service_mode": "truck",

                    "sortie_index": None,

                    "customer_type": (
                        customer.customer_type
                    ),

                    "weight": customer.weight,

                    "arrival_time": arrivals.get(
                        customer_id
                    ),

                    "planned_service": True
                })

            for sortie in pair.sorties:

                for customer_id in sortie.customers:

                    customer = customer_map[
                        customer_id
                    ]

                    rows.append({

                        "customer_id": customer_id,

                        "pair_id": pair.pair_id,

                        "service_mode": "drone",

                        "sortie_index": (
                            sortie.sortie_index
                        ),

                        "customer_type": (
                            customer.customer_type
                        ),

                        "weight": customer.weight,

                        "arrival_time": arrivals.get(
                            customer_id
                        ),

                        "planned_service": True
                    })

        for customer_id in solution.unserved_customers:

            customer = customer_map[customer_id]

            rows.append({

                "customer_id": customer_id,

                "pair_id": None,

                "service_mode": "unserved",

                "sortie_index": None,

                "customer_type": (
                    customer.customer_type
                ),

                "weight": customer.weight,

                "arrival_time": None,

                "planned_service": False
            })

        return sorted(
            rows,
            key=lambda row: row["customer_id"]
        )

    # ==============================================
    # 11. Main experiment export
    # ==============================================

    def export(
        self,
        result,
        instance,
        config,
        instance_name,
        seed=0,
        experiment_name=None,
        experiment_type="preliminary",
        source_instance_path=None
    ):

        if not result["success"]:

            raise ValueError(
                "Cannot export unsuccessful result"
            )

        if not result["feasible"]:

            raise ValueError(
                "Cannot export infeasible result"
            )

        if not result["complete"]:

            raise ValueError(
                "Cannot export incomplete result"
            )

        if experiment_name is None:

            experiment_name = (
                f"{experiment_type}_{instance_name}"
            )

        directory = (
            self.create_experiment_directory(
                result["algorithm"],
                experiment_name
            )
        )

        summary = self.create_summary(

            result,

            instance,

            instance_name,

            seed
        )

        metadata = {

            **self.get_environment_information(),

            "algorithm": result["algorithm"],

            "instance_name": instance_name,

            "experiment_type": experiment_type,

            "seed": seed,

            "source_instance_path": (
                source_instance_path
            ),

            "runtime_measurement": (
                "wall_clock_perf_counter"
            ),

            "actual_run_parameters": {

                "aco_iterations": result.get(
                    "aco_iterations"
                ),

                "ant_count": result.get(
                    "ant_count"
                ),

                "alns_iterations_per_ant": result.get(
                    "alns_iterations_per_ant"
                ),

                "ts_iterations": result.get(
                    "ts_iterations"
                )
            },

            "convergence_index_definition": (
                "ALNS iteration index for ACO-ALNS; "
                "not objective evaluation count"
            )
        }

        # Configuration

        self.write_json(

            directory / "config_used.json",

            config.data
        )

        # Instance

        self.write_json(

            directory / "instance_used.json",

            self.serialize_instance(instance)
        )

        # Metadata

        self.write_json(

            directory / "experiment_metadata.json",

            metadata
        )

        # Summary

        self.write_json(

            directory / "objective_summary.json",

            summary
        )

        # Cost breakdown

        self.write_json(

            directory / "cost_breakdown.json",

            {

                "initial": self.get_cost_breakdown(
                    result["initial_objective"]
                ),

                "optimized": self.get_cost_breakdown(
                    result["objective"]
                )
            }
        )

        # Initial solution

        self.write_json(

            directory / "initial_solution.json",

            self.serialize_solution(
                result["initial_solution"]
            )
        )

        # Optimized solution

        self.write_json(

            directory / "solution_detail.json",

            self.serialize_solution(
                result["best_solution"]
            )
        )

        # Customer report

        self.write_json(

            directory / "customer_service_report.json",

            self.create_customer_service_report(
                result,
                instance
            )
        )

        # Convergence

        convergence = result.get(
            "convergence_data", []
        )

        self.write_json(

            directory / "convergence_data.json",

            convergence
        )

        self.write_csv(

            directory / "convergence_data.csv",

            convergence
        )

        # Ant history

        self.write_csv(

            directory / "ant_history.csv",

            result.get("ant_history", [])
        )

        # Iteration history

        self.write_csv(

            directory / "iteration_history.csv",

            result.get("history", [])
        )

        # Timing

        self.write_json(

            directory / "timing_report.json",

            result.get("timing", {})
        )

        # Algorithm statistics

        self.write_json(

            directory / "algorithm_statistics.json",

            {

                "statistics": result.get(
                    "statistics", {}
                ),

                "pheromone_statistics": result.get(
                    "pheromone_statistics", {}
                )
            }
        )

        # Feasibility report

        self.write_json(

            directory / "feasibility_report.json",

            result["objective"]["feasibility"]
        )

        # Summary CSV

        self.write_csv(

            directory / "experiment_summary.csv",

            [summary]
        )

        return {

            "success": True,

            "directory": directory,

            "files": sorted(
                directory.iterdir()
            ),

            "summary": summary
        }

    # ==============================================
    # 12. Export report
    # ==============================================

    def print_report(self, exported):

        print("\n" + "=" * 65)

        print("EXPERIMENT EXPORT REPORT")

        print("=" * 65)

        print("Success:", exported["success"])

        print(
            "Directory:",
            exported["directory"]
        )

        print(
            "Exported files:",
            len(exported["files"])
        )

        for path in exported["files"]:

            print(
                path.name,
                "-",
                path.stat().st_size,
                "bytes"
            )

        print("=" * 65)


# ==================================================
# TESTS AND PRELIMINARY EXPERIMENT
# ==================================================

if __name__ == "__main__":

    from tempfile import TemporaryDirectory

    from config import Config
    from data_loader import load_instance, load_solution
    from distance import DistanceMatrix
    from aco_alns import ACOALNS

    ROOT = Path(__file__).resolve().parent.parent

    experiment = (
        ROOT
        / "DATA"
        / "Parameter Settings"
        / "S_N100"
    )

    instance_path = (
        experiment / "instance_used.json"
    )

    instance = load_instance(instance_path)

    config = Config(
        experiment / "config_used.json"
    )

    matrix = DistanceMatrix(instance)

    optimizer = ACOALNS(

        instance,

        config,

        matrix,

        seed=0
    )

    print("\n--- Preliminary ACO-ALNS Experiment ---")

    result = optimizer.run(

        aco_iterations=2,

        ant_count=2,

        alns_iterations=5,

        verbose=True
    )

    original_result = deepcopy(result)

    with TemporaryDirectory() as temp:

        exporter = ResultExporter(temp)

        # TEST 1

        print("\n--- Serialization Test ---")

        converted = exporter.make_serializable({

            "tuple": (1, 2, 3),

            "set": {1, 2, 3},

            "infinity": math.inf,

            "nan": math.nan,

            "path": Path("test.json")
        })

        assert converted["tuple"] == [1, 2, 3]

        assert converted["set"] == [1, 2, 3]

        assert converted["infinity"] is None

        assert converted["nan"] is None

        assert converted["path"] == "test.json"

        print("Serialization passed!")

        # TEST 2

        print("\n--- JSON Writer Test ---")

        json_path = exporter.write_json(

            Path(temp) / "test.json",

            converted
        )

        with json_path.open(
            encoding="utf-8"
        ) as file:

            loaded = json.load(file)

        assert loaded == converted

        print("JSON writer passed!")

        # TEST 3

        print("\n--- CSV Writer Test ---")

        csv_path = exporter.write_csv(

            Path(temp) / "test.csv",

            [

                {"iteration": 1, "cost": 40.0},

                {"iteration": 2, "cost": 35.0}
            ]
        )

        with csv_path.open(
            encoding="utf-8-sig"
        ) as file:

            rows = list(csv.DictReader(file))

        assert len(rows) == 2

        assert float(rows[1]["cost"]) == 35.0

        print("CSV writer passed!")

        # TEST 4

        print("\n--- Environment Test ---")

        environment = (
            exporter.get_environment_information()
        )

        assert environment["python_version"]

        assert environment["operating_system"]

        assert environment["timestamp_utc"]

        print("Environment test passed!")

        # TEST 5

        print("\n--- Solution Serialization Test ---")

        serialized = exporter.serialize_solution(
            result["best_solution"]
        )

        assert len(
            serialized["all_customers"]
        ) == 15

        assert serialized["unserved_customers"] == []

        print("Solution serialization passed!")

        # TEST 6

        print("\n--- Instance Serialization Test ---")

        serialized_instance = (
            exporter.serialize_instance(instance)
        )

        assert len(
            serialized_instance["customers"]
        ) == 15

        assert (
            serialized_instance["vehicle_pair_count"]
            == 1
        )

        print("Instance serialization passed!")

        # TEST 7

        print("\n--- Cost Breakdown Test ---")

        breakdown = exporter.get_cost_breakdown(
            result["objective"]
        )

        total = sum(

            breakdown[key]

            for key in (

                "z_fixed",

                "z_truck",

                "z_drone",

                "z_fail_expected",

                "z_tw_penalty",

                "z_unserved_penalty"
            )
        )

        assert abs(
            total - breakdown["z_total"]
        ) < 1e-9

        print("Cost breakdown passed!")

        # TEST 8

        print("\n--- Summary Test ---")

        summary = exporter.create_summary(

            result,

            instance,

            "S_N100",

            seed=0
        )

        assert summary["customer_count"] == 15

        assert summary["unserved_customers"] == 0

        assert summary["constraint_violations"] == 0

        assert summary["total_alns_iterations"] == 20

        print("Summary passed!")

        # TEST 9

        print("\n--- Customer Service Report Test ---")

        customers = (
            exporter.create_customer_service_report(
                result,
                instance
            )
        )

        assert len(customers) == 15

        assert {
            row["customer_id"]
            for row in customers
        } == set(range(1, 16))

        assert all(
            row["planned_service"]
            for row in customers
        )

        assert all(
            row["arrival_time"] is not None
            for row in customers
        )

        print("Customer service report passed!")

        # TEST 10

        print("\n--- Full Export Test ---")

        exported = exporter.export(

            result,

            instance,

            config,

            instance_name="S_N100",

            seed=0,

            experiment_name="Test_S_N100"
        )

        assert exported["success"]

        assert len(exported["files"]) == 16

        assert all(
            path.exists()
            for path in exported["files"]
        )

        print("Full export passed!")

        # TEST 11

        print("\n--- JSON Validity Test ---")

        for path in exported["files"]:

            if path.suffix == ".json":

                with path.open(
                    encoding="utf-8"
                ) as file:

                    json.load(file)

        print("JSON validity passed!")

        # TEST 12

        print("\n--- Convergence Export Test ---")

        with (
            exported["directory"]
            / "convergence_data.csv"
        ).open(
            encoding="utf-8-sig"
        ) as file:

            convergence = list(
                csv.DictReader(file)
            )

        assert len(convergence) == 21

        assert int(
            convergence[-1]["evaluation_index"]
        ) == 20

        assert abs(

            float(convergence[-1]["best_cost"])

            - result["best_cost"]

        ) < 1e-9

        print("Convergence export passed!")

        # TEST 13

        print("\n--- Solution Reload Test ---")

        reloaded = load_solution(

            exported["directory"]

            / "solution_detail.json"
        )

        assert reloaded == result["best_solution"]

        print("Solution reload passed!")

        # TEST 14

        print("\n--- Initial Solution Reload Test ---")

        reloaded_initial = load_solution(

            exported["directory"]

            / "initial_solution.json"
        )

        assert (
            reloaded_initial
            == result["initial_solution"]
        )

        print("Initial solution reload passed!")

        # TEST 15

        print("\n--- No Overwrite Test ---")

        second = exporter.export(

            result,

            instance,

            config,

            instance_name="S_N100",

            seed=0,

            experiment_name="Test_S_N100"
        )

        assert (
            second["directory"]
            != exported["directory"]
        )

        assert exported["directory"].exists()

        print("No overwrite passed!")

        # TEST 16

        print("\n--- Actual Parameters Test ---")

        with (

            exported["directory"]

            / "experiment_metadata.json"

        ).open(
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        parameters = metadata[
            "actual_run_parameters"
        ]

        assert parameters["aco_iterations"] == 2

        assert parameters["ant_count"] == 2

        assert parameters["alns_iterations_per_ant"] == 5

        print("Actual parameters passed!")

        # TEST 17

        print("\n--- Original Result Test ---")

        assert result == original_result

        print("Original result unchanged!")

    print("\nALL RESULT EXPORTER TESTS PASSED!")

    # ==============================================
    # Save actual preliminary experiment
    # ==============================================

    exporter = ResultExporter()

    exported = exporter.export(

        result,

        instance,

        config,

        instance_name="S_N100",

        seed=0,

        experiment_name="Preliminary_S_N100",

        experiment_type="preliminary",

        source_instance_path=instance_path
    )

    exporter.print_report(exported)

    print("\nPRELIMINARY EXPERIMENT SAVED SUCCESSFULLY!")
