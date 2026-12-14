
import argparse
import csv
import json
import math
import time
import traceback
import hashlib

from copy import deepcopy
from datetime import datetime
from pathlib import Path

from config import Config
from data_loader import load_instance
from distance import DistanceMatrix
from objective import ObjectiveCalculator
from aco_alns import ACOALNS
from result_exporter import ResultExporter
from visualization import ExperimentVisualizer


ROOT = Path(__file__).resolve().parent.parent

CONFIG_PATH = (
    ROOT
    / "DATA"
    / "Parameter Settings"
    / "S_N100"
    / "config_used.json"
)

INSTANCE_DIRECTORY = (
    ROOT / "examples" / "deterministic"
)

OUTPUT_ROOT = (
    ROOT / "RESULTS" / "BENCHMARK_VALIDATION"
)


# ==================================================
# 1. Published Table 5 reference values
# ==================================================

REFERENCES = [

    {
        "instance": "8c-1v-c",
        "filename": "small_8c_1v_seed1.json",
        "customer_count": 8,
        "distribution": "clustered",
        "gurobi_cost": 29.294,
        "gurobi_status": "Optimal",
        "reference_aco_cost": 29.294,
        "reference_aco_time": 9.74
    },

    {
        "instance": "8c-1v-r",
        "filename": "small_8c_1v_seed2.json",
        "customer_count": 8,
        "distribution": "random",
        "gurobi_cost": 30.965,
        "gurobi_status": "Optimal",
        "reference_aco_cost": 30.965,
        "reference_aco_time": 9.47
    },

    {
        "instance": "8c-1v-m",
        "filename": "small_8c_1v_seed3.json",
        "customer_count": 8,
        "distribution": "mixed",
        "gurobi_cost": 27.975,
        "gurobi_status": "Optimal",
        "reference_aco_cost": 27.975,
        "reference_aco_time": 11.09
    },

    {
        "instance": "10c-1v-c",
        "filename": "small_10c_1v_seed1.json",
        "customer_count": 10,
        "distribution": "clustered",
        "gurobi_cost": 33.373,
        "gurobi_status": "Optimal",
        "reference_aco_cost": 33.373,
        "reference_aco_time": 29.15
    },

    {
        "instance": "10c-1v-r",
        "filename": "small_10c_1v_seed2.json",
        "customer_count": 10,
        "distribution": "random",
        "gurobi_cost": 37.395,
        "gurobi_status": "Optimal",
        "reference_aco_cost": 37.395,
        "reference_aco_time": 16.82
    },

    {
        "instance": "10c-1v-m",
        "filename": "small_10c_1v_seed3.json",
        "customer_count": 10,
        "distribution": "mixed",
        "gurobi_cost": 32.235,
        "gurobi_status": "Feasible",
        "reference_aco_cost": 31.519,
        "reference_aco_time": 22.71
    }
]


class BenchmarkValidator:

    def __init__(
        self,
        config_path=CONFIG_PATH,
        instance_directory=INSTANCE_DIRECTORY,
        output_root=OUTPUT_ROOT,
        seed=0,
        quick=False
    ):

        self.config_path = Path(config_path)

        self.instance_directory = Path(
            instance_directory
        )

        self.output_root = Path(output_root)

        self.seed = seed
        self.quick = quick

        self.results = []

        if quick:

            self.aco_iterations = 2
            self.ant_count = 2
            self.alns_iterations = 5

        else:

            self.aco_iterations = 5
            self.ant_count = 5
            self.alns_iterations = 100

        self.exporter = ResultExporter(
            output_root=self.output_root
        )

    # ==============================================
    # 2. Utility functions
    # ==============================================

    @staticmethod
    def calculate_gap(our_cost, reference_cost):

        if not math.isfinite(our_cost):

            raise ValueError(
                "Our cost must be finite"
            )

        if (
            not math.isfinite(reference_cost)
            or reference_cost <= 0
        ):

            raise ValueError(
                "Reference cost must be positive"
            )

        return (
            (our_cost - reference_cost)
            / reference_cost
            * 100
        )

    @staticmethod
    def calculate_file_hash(path):

        return hashlib.sha256(
            Path(path).read_bytes()
        ).hexdigest()

    def create_output_directory(self):

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        mode = (
            "Quick" if self.quick else "Full"
        )

        directory = (
            self.output_root
            / f"Table5_{mode}_{timestamp}"
        )

        directory.mkdir(
            parents=True,
            exist_ok=False
        )

        return directory

    # ==============================================
    # 3. Validate input files
    # ==============================================

    def validate_input_files(self, references):

        if not self.config_path.is_file():

            raise FileNotFoundError(
                self.config_path
            )

        names = set()

        for reference in references:

            name = reference["instance"]

            if name in names:

                raise ValueError(
                    f"Duplicate reference: {name}"
                )

            names.add(name)

            path = (
                self.instance_directory
                / reference["filename"]
            )

            if not path.is_file():

                raise FileNotFoundError(path)

            for key in (
                "gurobi_cost",
                "reference_aco_cost"
            ):

                if reference[key] <= 0:

                    raise ValueError(
                        f"Invalid reference: {name}"
                    )

        return True

    # ==============================================
    # 4. Effective experiment configuration
    # ==============================================

    def create_config(self, customer_count):

        config = Config(self.config_path)

        config.data = deepcopy(config.data)

        config.data["deterministic"] = True

        config.data["aco"][
            "max_iterations"
        ] = self.aco_iterations

        config.data["aco"][
            "ant_count"
        ] = self.ant_count

        config.data["alns"][
            "iterations"
        ] = self.alns_iterations

        # Retain the existing S_N100 removal
        # settings for this validation experiment.

        q_min = config.data["alns"][
            "remove_count_min"
        ]

        q_max = config.data["alns"][
            "remove_count_max"
        ]

        if not (
            1 <= q_min <= q_max <= customer_count
        ):

            raise ValueError(
                "Invalid ALNS removal settings"
            )

        config.data["etprc"]["k_cluster"] = 1

        return config

    # ==============================================
    # 5. Validate deterministic instance
    # ==============================================

    def validate_instance(
        self,
        instance,
        reference,
        config
    ):

        if instance.customer_count != (
            reference["customer_count"]
        ):

            raise ValueError(
                "Unexpected customer count"
            )

        if instance.vehicle_pair_count != 1:

            raise ValueError(
                "Expected one vehicle pair"
            )

        if len(instance.trucks) != 1:

            raise ValueError(
                "Expected one truck"
            )

        if len(instance.drones) != 1:

            raise ValueError(
                "Expected one drone"
            )

        if instance.depot.depot_id != 0:

            raise ValueError(
                "Unexpected depot ID"
            )

        customer_ids = [

            customer.customer_id

            for customer in instance.customers
        ]

        if len(set(customer_ids)) != len(
            customer_ids
        ):

            raise ValueError(
                "Duplicate customer IDs"
            )

        slot_count = config.get(
            "time",
            "num_time_slots"
        )

        for customer in instance.customers:

            if customer.weight <= 0:

                raise ValueError(
                    "Non-positive customer weight"
                )

            if customer.customer_type not in (
                "pickup",
                "delivery"
            ):

                raise ValueError(
                    "Invalid customer type"
                )

            if len(
                customer.home_probabilities
            ) != slot_count:

                raise ValueError(
                    "Unexpected probability slots"
                )

            if not all(

                math.isclose(
                    probability,
                    1.0,
                    abs_tol=1e-9
                )

                for probability in
                customer.home_probabilities

            ):

                raise ValueError(
                    "Non-deterministic instance"
                )

        return True

    # ==============================================
    # 6. Independent objective recalculation
    # ==============================================

    def verify_solution(
        self,
        result,
        instance,
        config,
        matrix
    ):

        objective = ObjectiveCalculator(
            instance,
            config,
            matrix
        )

        verification = objective.evaluate(
            result["solution"]
        )

        if not verification["feasible"]:

            raise ValueError(
                "Final solution is infeasible"
            )

        if not verification["complete"]:

            raise ValueError(
                "Final solution is incomplete"
            )

        if not math.isclose(

            verification["z_total"],

            result["final_cost"],

            rel_tol=1e-9,

            abs_tol=1e-8

        ):

            raise ValueError(
                "Objective recalculation mismatch"
            )

        if result["final_cost"] > (
            result["initial_cost"] + 1e-8
        ):

            raise ValueError(
                "Final solution worse than initial"
            )

        expected = {

            customer.customer_id

            for customer in instance.customers
        }

        served = result[
            "solution"
        ].get_served_customers()

        if len(served) != len(expected):

            raise ValueError(
                "Duplicate or missing customers"
            )

        if set(served) != expected:

            raise ValueError(
                "Customer assignment mismatch"
            )

        if not math.isclose(

            verification["z_fail_expected"],

            0.0,

            abs_tol=1e-9

        ):

            raise ValueError(
                "Unexpected deterministic failure cost"
            )

        return verification

    # ==============================================
    # 7. Interpret benchmark gap
    # ==============================================

    def classify_result(
        self,
        cost,
        reference,
        tolerance=0.0005
    ):

        gurobi = reference["gurobi_cost"]

        aco = reference["reference_aco_cost"]

        # Published values are rounded to
        # three decimal places.

        if (
            reference["gurobi_status"] == "Optimal"
            and cost < gurobi - tolerance - 1e-9
        ):

            return "CHECK_MODEL_MISMATCH"

        if abs(cost - aco) <= tolerance + 1e-9:

            return "MATCH_REFERENCE"

        if cost < aco:

            return "BETTER_THAN_REFERENCE"

        return "ABOVE_REFERENCE"

    # ==============================================
    # 8. Run one benchmark instance
    # ==============================================

    def run_instance(
        self,
        reference,
        batch_directory
    ):

        name = reference["instance"]

        print("\n" + "=" * 65)

        print("BENCHMARK:", name)

        print("=" * 65)

        path = (
            self.instance_directory
            / reference["filename"]
        )

        row = deepcopy(reference)

        row.update({

            "seed": self.seed,

            "mode": (
                "quick" if self.quick else "full"
            ),

            "success": False,

            "feasible": None,

            "complete": None,

            "initial_cost": None,

            "our_aco_cost": None,

            "gap_to_reference_aco_percent": None,

            "gap_to_gurobi_percent": None,

            "wall_clock_time_seconds": None,

            "aco_iterations": None,

            "ant_count": self.ant_count,

            "alns_iterations_per_ant":
                self.alns_iterations,

            "total_alns_iterations": None,

            "validation_status": "NOT_STARTED",

            "artifact_status": "NOT_STARTED",

            "result_directory": None,

            "error": None
        })

        try:

            config = self.create_config(
                reference["customer_count"]
            )

            instance = load_instance(path)

            self.validate_instance(
                instance,
                reference,
                config
            )

            row["instance_sha256"] = (
                self.calculate_file_hash(path)
            )

            row["config_sha256"] = (
                self.calculate_file_hash(
                    self.config_path
                )
            )

            matrix = DistanceMatrix(
                instance,
                truck_metric="euclidean"
            )

            algorithm = ACOALNS(
                instance,
                config,
                matrix,
                seed=self.seed
            )

            start_time = time.perf_counter()

            result = algorithm.run(

                aco_iterations=self.aco_iterations,

                ant_count=self.ant_count,

                alns_iterations=self.alns_iterations,

                allow_relaxed=True,

                enable_cross_cluster=True,

                verbose=True
            )

            row["wall_clock_time_seconds"] = (
                time.perf_counter() - start_time
            )

            row["feasible"] = result["feasible"]

            row["complete"] = result["complete"]

            if not result["success"]:

                raise RuntimeError(
                    "ACO-ALNS execution failed"
                )

            verification = self.verify_solution(

                result,

                instance,

                config,

                matrix
            )

            cost = result["final_cost"]

            row.update({

                "success": True,

                "initial_cost":
                    result["initial_cost"],

                "our_aco_cost": cost,

                "gap_to_reference_aco_percent":
                    self.calculate_gap(
                        cost,
                        reference["reference_aco_cost"]
                    ),

                "gap_to_gurobi_percent":
                    self.calculate_gap(
                        cost,
                        reference["gurobi_cost"]
                    ),

                "improvement_percent":
                    result["improvement_percent"],

                "aco_iterations":
                    result["aco_iterations"],

                "total_alns_iterations":
                    result["statistics"][
                        "total_alns_iterations"
                    ],

                "constraint_violations":
                    verification["feasibility"][
                        "violation_count"
                    ],

                "truck_distance_km":
                    verification[
                        "total_truck_distance"
                    ],

                "drone_energy_wh":
                    verification[
                        "total_drone_energy"
                    ],

                "makespan_minutes":
                    verification["makespan"],

                "validation_status":
                    self.classify_result(
                        cost,
                        reference
                    )
            })

            # Exporting failures are recorded separately
            # from optimization failures.

            try:

                exporter = ResultExporter(
                    output_root=batch_directory
                )

                export_result = exporter.export(

                    result=result,

                    instance=instance,

                    config=config,

                    instance_name=name,

                    seed=self.seed,

                    experiment_name=name,

                    experiment_type=(
                        "benchmark_quick"
                        if self.quick
                        else "benchmark_full"
                    ),

                    source_instance_path=str(path)
                )

                directory = Path(
                    export_result["directory"]
                )

                row["result_directory"] = str(
                    directory
                )

                # Preserve the original input JSON,
                # including its top-level depot_id.

                original_instance = json.loads(
                    path.read_text(encoding="utf-8")
                )

                self.exporter.write_json(

                    directory / "source_instance.json",

                    original_instance
                )

                self.exporter.write_json(

                    directory / "reference_comparison.json",

                    row
                )

                visualizer = ExperimentVisualizer(
                    directory
                )

                figures = visualizer.generate_all()

                row["figure_count"] = figures[
                    "figure_count"
                ]

                row["artifact_status"] = "EXPORTED"

                self.exporter.write_json(

                    directory / "reference_comparison.json",

                    row
                )

            except Exception as error:

                row["artifact_status"] = (
                    "EXPORT_FAILED"
                )

                row["error"] = str(error)

                row["traceback"] = (
                    traceback.format_exc()
                )

            print("\nOur cost:", cost)

            print(
                "Reference ACO cost:",
                reference["reference_aco_cost"]
            )

            print(
                "Gap to reference ACO:",
                f"{row['gap_to_reference_aco_percent']:.4f}%"
            )

            print(
                "Gap to Gurobi:",
                f"{row['gap_to_gurobi_percent']:.4f}%"
            )

            print(
                "Validation:",
                row["validation_status"]
            )

            print(
                "Artifacts:",
                row["artifact_status"]
            )

        except Exception as error:

            row["success"] = False

            row["validation_status"] = "FAILED"

            row["error"] = str(error)

            row["traceback"] = (
                traceback.format_exc()
            )

            print("FAILED:", error)

        return row

    # ==============================================
    # 9. Export batch summary
    # ==============================================

    def save_summary(self, directory):

        self.exporter.write_json(

            directory / "benchmark_results.json",

            self.results
        )

        self.exporter.write_csv(

            directory / "benchmark_results.csv",

            self.results
        )

        successful = [

            row

            for row in self.results

            if row["success"]
        ]

        summary = {

            "experiment_type":
                "reference_validation",

            "mode":
                "quick" if self.quick else "full",

            "seed": self.seed,

            "instance_count": len(self.results),

            "successful_instances":
                len(successful),

            "failed_instances":
                len(self.results) - len(successful),

            "exported_instances": sum(

                row["artifact_status"] == "EXPORTED"

                for row in self.results
            ),

            "matched_reference": sum(

                row["validation_status"]
                == "MATCH_REFERENCE"

                for row in self.results
            ),

            "model_mismatch_warnings": sum(

                row["validation_status"]
                == "CHECK_MODEL_MISMATCH"

                for row in self.results
            ),

            "mean_gap_to_reference_aco_percent": (

                sum(

                    row["gap_to_reference_aco_percent"]

                    for row in successful

                ) / len(successful)

                if successful else None
            ),

            "total_solver_time_seconds": sum(

                row["wall_clock_time_seconds"] or 0

                for row in self.results
            ),

            "aco_iterations":
                self.aco_iterations,

            "ant_count":
                self.ant_count,

            "alns_iterations_per_ant":
                self.alns_iterations,

            "reference_values_rounded_decimals": 3,

            "comparison_tolerance": 0.0005,

            "model_equivalence_verified": False,

            "runtime_measurement":
                "Wall-clock time, including EFPRC"
        }

        self.exporter.write_json(

            directory / "benchmark_summary.json",

            summary
        )

        return summary

    # ==============================================
    # 10. Benchmark comparison chart
    # ==============================================

    def plot_comparison(self, directory):

        import matplotlib.pyplot as plt
        import numpy as np

        rows = [

            row

            for row in self.results

            if row["success"]
        ]

        if not rows:

            return None

        names = [
            row["instance"] for row in rows
        ]

        gurobi = [
            row["gurobi_cost"] for row in rows
        ]

        reference_aco = [

            row["reference_aco_cost"]

            for row in rows
        ]

        our_aco = [

            row["our_aco_cost"]

            for row in rows
        ]

        x = np.arange(len(names))

        width = 0.25

        fig, ax = plt.subplots(
            figsize=(12, 6)
        )

        bars1 = ax.bar(

            x - width,

            gurobi,

            width,

            label="Published Gurobi",

            color="#64748B"
        )

        bars2 = ax.bar(

            x,

            reference_aco,

            width,

            label="Published ACO-ALNS",

            color="#EA580C"
        )

        bars3 = ax.bar(

            x + width,

            our_aco,

            width,

            label="Implemented ACO-ALNS",

            color="#2563EB"
        )

        for bars in (bars1, bars2, bars3):

            ax.bar_label(

                bars,

                fmt="%.3f",

                padding=3,

                fontsize=8,

                rotation=90
            )

        ax.set_xticks(x)

        ax.set_xticklabels(names)

        ax.set_ylabel("Objective Function Value")

        ax.set_xlabel("Benchmark Instance")

        mode = (
            "Quick Run" if self.quick else "Full Run"
        )

        ax.set_title(
            f"Table 5 Reference Comparison - {mode}"
        )

        ax.set_ylim(

            0,

            max(gurobi + reference_aco + our_aco)
            * 1.25
        )

        ax.legend()

        ax.grid(axis="y", alpha=0.2)

        fig.tight_layout()

        fig.savefig(

            directory / "benchmark_comparison.png",

            dpi=300,

            bbox_inches="tight"
        )

        fig.savefig(

            directory / "benchmark_comparison.pdf",

            bbox_inches="tight"
        )

        plt.close(fig)

    # ==============================================
    # 11. Run benchmark batch
    # ==============================================

    def run(self, references=None):

        if references is None:

            references = REFERENCES

        if not references:

            raise ValueError(
                "No benchmark instances selected"
            )

        self.validate_input_files(references)

        directory = self.create_output_directory()

        self.results = []

        for index, reference in enumerate(
            references,
            start=1
        ):

            print(
                f"\nInstance {index}/{len(references)}"
            )

            row = self.run_instance(

                reference,

                directory
            )

            self.results.append(row)

            # Save after every instance so completed
            # experiments are not lost if interrupted.

            self.save_summary(directory)

        summary = self.save_summary(directory)

        self.plot_comparison(directory)

        return {

            "directory": directory,

            "results": self.results,

            "summary": summary
        }

    # ==============================================
    # 12. Print final report
    # ==============================================

    def print_report(self, result):

        print("\n" + "=" * 80)

        print("TABLE 5 BENCHMARK VALIDATION")

        print("=" * 80)

        print(

            f"{'Instance':<12}"

            f"{'Gurobi':>10}"

            f"{'Ref ACO':>10}"

            f"{'Our ACO':>10}"

            f"{'Gap %':>10}"

            f"{'Time(s)':>10}"
        )

        print("-" * 80)

        for row in result["results"]:

            if not row["success"]:

                print(

                    f"{row['instance']:<12}"

                    f" FAILED: {row['error']}"
                )

                continue

            print(

                f"{row['instance']:<12}"

                f"{row['gurobi_cost']:>10.3f}"

                f"{row['reference_aco_cost']:>10.3f}"

                f"{row['our_aco_cost']:>10.3f}"

                f"{row['gap_to_reference_aco_percent']:>10.3f}"

                f"{row['wall_clock_time_seconds']:>10.3f}"
            )

        print("-" * 80)

        for row in result["results"]:

            print(

                row["instance"],

                row["validation_status"],

                row["artifact_status"]
            )

        print("\nSummary:")

        for key, value in result["summary"].items():

            print(f"{key}: {value}")

        print("\nDirectory:", result["directory"])

        print("=" * 80)


# ==================================================
# 13. Tests
# ==================================================

def run_tests():

    validator = BenchmarkValidator(quick=True)

    # TEST 1

    print("\n--- Reference Data Test ---")

    assert len(REFERENCES) == 6

    assert len({

        row["instance"] for row in REFERENCES

    }) == 6

    print("Reference data passed!")

    # TEST 2

    print("\n--- Gap Calculation Test ---")

    assert math.isclose(

        validator.calculate_gap(110, 100),

        10
    )

    assert math.isclose(

        validator.calculate_gap(90, 100),

        -10
    )

    assert validator.calculate_gap(100, 100) == 0

    print("Gap calculation passed!")

    # TEST 3

    print("\n--- Invalid Reference Test ---")

    try:

        validator.calculate_gap(30, 0)

    except ValueError:

        pass

    else:

        raise AssertionError(
            "Zero reference was accepted"
        )

    print("Invalid reference passed!")

    # TEST 4

    print("\n--- Input File Test ---")

    assert validator.validate_input_files(
        REFERENCES
    )

    print("Input files passed!")

    # TEST 5

    print("\n--- Effective Configuration Test ---")

    config = validator.create_config(8)

    assert config.data["deterministic"] is True

    assert config.data["aco"]["max_iterations"] == 2

    assert config.data["aco"]["ant_count"] == 2

    assert config.data["alns"]["iterations"] == 5

    print("Effective configuration passed!")

    # TEST 6

    print("\n--- Original Configuration Test ---")

    original = Config(CONFIG_PATH)

    assert original.data["aco"][
        "max_iterations"
    ] == 5

    assert original.data["alns"][
        "iterations"
    ] == 100

    print("Original configuration unchanged!")

    # TEST 7

    print("\n--- Deterministic Dataset Test ---")

    for reference in REFERENCES:

        instance = load_instance(

            INSTANCE_DIRECTORY
            / reference["filename"]
        )

        config = validator.create_config(

            reference["customer_count"]
        )

        assert validator.validate_instance(

            instance,

            reference,

            config
        )

        print(
            reference["instance"],
            "passed!"
        )

    # TEST 8

    print("\n--- Benchmark Classification Test ---")

    reference = REFERENCES[0]

    assert validator.classify_result(

        29.294,

        reference

    ) == "MATCH_REFERENCE"

    assert validator.classify_result(

        30.0,

        reference

    ) == "ABOVE_REFERENCE"

    assert validator.classify_result(

        28.0,

        reference

    ) == "CHECK_MODEL_MISMATCH"

    print("Benchmark classification passed!")

    # TEST 9

    print("\n--- Rounded Reference Test ---")

    assert validator.classify_result(

        29.2938,

        REFERENCES[0]

    ) == "MATCH_REFERENCE"

    print("Rounded reference passed!")

    # TEST 10

    print("\n--- Non-Optimal Gurobi Test ---")

    assert validator.classify_result(

        31.0,

        REFERENCES[-1]

    ) == "BETTER_THAN_REFERENCE"

    print("Non-optimal Gurobi test passed!")

    # TEST 11

    print("\n--- Full Budget Test ---")

    full = BenchmarkValidator(quick=False)

    assert full.aco_iterations == 5

    assert full.ant_count == 5

    assert full.alns_iterations == 100

    assert (

        full.aco_iterations
        * full.ant_count
        * full.alns_iterations

    ) == 2500

    print("Full budget passed!")

    # TEST 12

    print("\n--- Dataset Hash Test ---")

    path = (

        INSTANCE_DIRECTORY

        / REFERENCES[0]["filename"]
    )

    first = validator.calculate_file_hash(path)

    second = validator.calculate_file_hash(path)

    assert len(first) == 64

    assert first == second

    print("Dataset hash passed!")

    print("\nALL BENCHMARK UNIT TESTS PASSED!")


# ==================================================
# 14. Command-line execution
# ==================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(

        description="Table 5 Benchmark Validation"
    )

    parser.add_argument(

        "--full",

        action="store_true",

        help="Use full ACO-ALNS search budget"
    )

    parser.add_argument(

        "--instance",

        choices=[

            reference["instance"]

            for reference in REFERENCES
        ],

        help="Run only one benchmark instance"
    )

    parser.add_argument(

        "--tests-only",

        action="store_true",

        help="Run unit tests without optimization"
    )

    args = parser.parse_args()

    run_tests()

    if not args.tests_only:

        selected = [

            reference

            for reference in REFERENCES

            if (
                args.instance is None
                or reference["instance"]
                == args.instance
            )
        ]

        validator = BenchmarkValidator(

            seed=0,

            quick=not args.full
        )

        result = validator.run(selected)

        validator.print_report(result)

        if any(

            not row["success"]

            or row["artifact_status"] != "EXPORTED"

            for row in result["results"]

        ):

            raise SystemExit(1)
