
import csv
import json
import math

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.lines import Line2D


class ExperimentVisualizer:

    def __init__(self, experiment_directory, dpi=300):

        self.directory = Path(experiment_directory)

        if not self.directory.is_dir():

            raise FileNotFoundError(
                f"Experiment not found: {self.directory}"
            )

        self.output_directory = (
            self.directory / "figures"
        )

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.dpi = dpi

        self.generated_files = []

        self.colors = {

            "initial": "#94A3B8",
            "optimized": "#2563EB",
            "truck": "#2563EB",
            "drone": "#EA580C",
            "depot": "#111827",
            "delivery": "#16A34A",
            "pickup": "#9333EA",
            "warning": "#DC2626"
        }

        self.configure_style()

        self.load_data()

    # ==============================================
    # 1. Academic figure style
    # ==============================================

    def configure_style(self):

        plt.rcParams.update({

            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white"
        })

    # ==============================================
    # 2. Read experiment files
    # ==============================================

    def read_json(self, filename):

        path = self.directory / filename

        with path.open(
            encoding="utf-8"
        ) as file:

            return json.load(file)

    def read_csv(self, filename):

        path = self.directory / filename

        with path.open(
            encoding="utf-8-sig",
            newline=""
        ) as file:

            return list(csv.DictReader(file))

    def load_data(self):

        self.summary = self.read_json(
            "objective_summary.json"
        )

        self.metadata = self.read_json(
            "experiment_metadata.json"
        )

        self.costs = self.read_json(
            "cost_breakdown.json"
        )

        self.instance = self.read_json(
            "instance_used.json"
        )

        self.initial_solution = self.read_json(
            "initial_solution.json"
        )

        self.optimized_solution = self.read_json(
            "solution_detail.json"
        )

        self.convergence = self.read_json(
            "convergence_data.json"
        )

        self.timing = self.read_json(
            "timing_report.json"
        )

        self.feasibility = self.read_json(
            "feasibility_report.json"
        )

        self.customer_report = self.read_json(
            "customer_service_report.json"
        )

        self.config = self.read_json(
            "config_used.json"
        )

        self.algorithm = self.summary["algorithm"]

        self.instance_name = (
            self.summary["instance_name"]
        )

    # ==============================================
    # 3. Save figures
    # ==============================================

    def save_figure(self, figure, filename):

        figure.tight_layout()

        png_path = (
            self.output_directory
            / f"{filename}.png"
        )

        pdf_path = (
            self.output_directory
            / f"{filename}.pdf"
        )

        figure.savefig(
            png_path,
            dpi=self.dpi,
            bbox_inches="tight"
        )

        figure.savefig(
            pdf_path,
            bbox_inches="tight"
        )

        plt.close(figure)

        self.generated_files.extend([
            png_path,
            pdf_path
        ])

        return png_path, pdf_path

    # ==============================================
    # 4. Convergence curve
    # ==============================================

    def plot_convergence(self):

        iterations = np.array([

            row["evaluation_index"]

            for row in self.convergence

        ], dtype=int)

        best_costs = np.array([

            row["best_cost"]

            for row in self.convergence

        ], dtype=float)

        initial_cost = self.summary[
            "initial_cost"
        ]

        final_cost = self.summary[
            "final_cost"
        ]

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        ax.step(

            iterations,

            best_costs,

            where="post",

            linewidth=2,

            color=self.colors["optimized"],

            label="Best-so-far cost"
        )

        ax.axhline(

            initial_cost,

            color=self.colors["initial"],

            linestyle="--",

            label="Initial EFPRC cost"
        )

        ax.scatter(

            iterations[-1],

            best_costs[-1],

            color=self.colors["optimized"],

            zorder=5
        )

        ax.annotate(

            f"Final cost: {final_cost:.4f}",

            xy=(
                iterations[-1],
                best_costs[-1]
            ),

            xytext=(-15, 20),

            textcoords="offset points",

            ha="right",

            arrowprops={
                "arrowstyle": "->"
            }
        )

        ax.set_title(
            f"{self.algorithm} Convergence"
            f" - {self.instance_name}"
        )

        ax.set_xlabel(
            "Cumulative ALNS Iterations"
        )

        ax.set_ylabel(
            "Objective Function Value"
        )

        ax.grid(
            alpha=0.2
        )

        ax.legend()

        return self.save_figure(
            fig,
            "convergence_curve"
        )

    # ==============================================
    # 5. Cost breakdown comparison
    # ==============================================

    def plot_cost_breakdown(self):

        components = {

            "Fixed": "z_fixed",

            "Truck": "z_truck",

            "Drone": "z_drone",

            "Expected\nFailure": "z_fail_expected",

            "Time Window\nPenalty": "z_tw_penalty",

            "Unserved\nPenalty": "z_unserved_penalty"
        }

        labels = list(components.keys())

        initial = [

            self.costs["initial"][key]

            for key in components.values()
        ]

        optimized = [

            self.costs["optimized"][key]

            for key in components.values()
        ]

        x = np.arange(len(labels))

        width = 0.35

        fig, ax = plt.subplots(
            figsize=(10, 5)
        )

        bars_initial = ax.bar(

            x - width / 2,

            initial,

            width,

            label="Initial Solution",

            color=self.colors["initial"]
        )

        bars_optimized = ax.bar(

            x + width / 2,

            optimized,

            width,

            label="Optimized Solution",

            color=self.colors["optimized"]
        )

        ax.bar_label(
            bars_initial,
            fmt="%.2f",
            padding=3,
            fontsize=8
        )

        ax.bar_label(
            bars_optimized,
            fmt="%.2f",
            padding=3,
            fontsize=8
        )

        ax.set_xticks(x)

        ax.set_xticklabels(labels)

        ax.set_ylabel("Cost")

        ax.set_title(
            f"Cost Breakdown - {self.instance_name}"
        )

        ax.set_ylim(
            0,
            max(initial + optimized) * 1.18
        )

        ax.legend()

        ax.grid(
            axis="y",
            alpha=0.2
        )

        return self.save_figure(
            fig,
            "cost_breakdown"
        )

    # ==============================================
    # 6. Execution time distribution
    # ==============================================

    def get_timing_components(self):

        components = {

            "Initialization": self.timing.get(
                "initialization_time", 0
            ),

            "Ant Construction": self.timing.get(
                "construction_time", 0
            ),

            "ALNS Refinement": self.timing.get(
                "alns_time", 0
            ),

            "Pheromone Update": self.timing.get(
                "pheromone_time", 0
            )
        }

        total = self.timing["total_time"]

        recorded = sum(components.values())

        if recorded > total + 1e-6:

            raise ValueError(
                "Timing components exceed total time"
            )

        components["Other"] = max(
            0,
            total - recorded
        )

        return components

    def plot_execution_time(self):

        components = (
            self.get_timing_components()
        )

        labels = list(components.keys())

        values = list(components.values())

        total = self.timing["total_time"]

        if total <= 0:

            raise ValueError(
                "Total execution time must be positive"
            )

        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        bars = ax.barh(

            labels,

            values,

            color=self.colors["optimized"]
        )

        annotations = [

            f"{value:.4f} s "
            f"({100 * value / total:.2f}%)"

            for value in values
        ]

        ax.bar_label(

            bars,

            labels=annotations,

            padding=5,

            fontsize=9
        )

        ax.set_xlim(
            0,
            max(values) * 1.45
        )

        ax.invert_yaxis()

        ax.set_xlabel(
            "Wall-clock Time (seconds)"
        )

        ax.set_title(

            f"Execution Time Distribution\n"
            f"Total: {total:.4f} seconds"
        )

        ax.grid(
            axis="x",
            alpha=0.2
        )

        return self.save_figure(
            fig,
            "execution_time"
        )

    # ==============================================
    # 7. Customer coordinates
    # ==============================================

    def get_coordinates(self):

        depot = self.instance["depot"]

        coordinates = {

            depot["depot_id"]: (

                depot["x"],

                depot["y"]
            )
        }

        for customer in self.instance["customers"]:

            coordinates[
                customer["customer_id"]
            ] = (

                customer["x"],

                customer["y"]
            )

        return coordinates

    # ==============================================
    # 8. Draw directed route
    # ==============================================

    def draw_route(

        self,

        ax,

        route,

        coordinates,

        color,

        linestyle="-",

        linewidth=1.8
    ):

        if len(route) < 2:

            return

        for start, end in zip(
            route[:-1],
            route[1:]
        ):

            x1, y1 = coordinates[start]

            x2, y2 = coordinates[end]

            ax.plot(

                [x1, x2],

                [y1, y2],

                color=color,

                linestyle=linestyle,

                linewidth=linewidth,

                alpha=0.8,

                zorder=1
            )

            if start == end:

                continue

            # Direction arrow at the middle
            # of each route segment.

            ax.annotate(

                "",

                xy=(

                    x1 + 0.60 * (x2 - x1),

                    y1 + 0.60 * (y2 - y1)
                ),

                xytext=(

                    x1 + 0.40 * (x2 - x1),

                    y1 + 0.40 * (y2 - y1)
                ),

                arrowprops={

                    "arrowstyle": "->",

                    "color": color,

                    "lw": linewidth
                },

                zorder=2
            )

    # ==============================================
    # 9. Spatial truck-drone route map
    # ==============================================

    def plot_route_map(

        self,

        solution,

        title,

        filename
    ):

        coordinates = self.get_coordinates()

        fig, ax = plt.subplots(
            figsize=(8, 8)
        )

        for pair in solution["vehicle_pairs"]:

            self.draw_route(

                ax,

                pair["truck_route"],

                coordinates,

                self.colors["truck"],

                linestyle="-",

                linewidth=2
            )

            for sortie in pair["sorties"]:

                route = [

                    sortie["launch_node"],

                    *sortie["customers"],

                    sortie["recovery_node"]
                ]

                self.draw_route(

                    ax,

                    route,

                    coordinates,

                    self.colors["drone"],

                    linestyle="--",

                    linewidth=1.5
                )

        for customer in self.instance["customers"]:

            customer_id = customer["customer_id"]

            x, y = coordinates[customer_id]

            is_delivery = (

                customer["customer_type"]
                == "delivery"
            )

            color = (

                self.colors["delivery"]

                if is_delivery

                else self.colors["pickup"]
            )

            marker = (
                "o" if is_delivery else "^"
            )

            ax.scatter(

                x,

                y,

                s=65,

                color=color,

                marker=marker,

                edgecolor="white",

                linewidth=0.8,

                zorder=4
            )

            ax.annotate(

                str(customer_id),

                (x, y),

                xytext=(5, 5),

                textcoords="offset points",

                fontsize=9,

                zorder=5
            )

        depot_id = self.instance[
            "depot"
        ]["depot_id"]

        depot_x, depot_y = coordinates[depot_id]

        ax.scatter(

            depot_x,

            depot_y,

            marker="s",

            s=150,

            color=self.colors["depot"],

            zorder=5
        )

        ax.annotate(

            "Depot",

            (depot_x, depot_y),

            xytext=(8, 8),

            textcoords="offset points",

            fontweight="bold"
        )

        legend = [

            Line2D(

                [0], [0],

                color=self.colors["truck"],

                linewidth=2,

                label="Truck Route"
            ),

            Line2D(

                [0], [0],

                color=self.colors["drone"],

                linestyle="--",

                label="Drone Sortie"
            ),

            Line2D(

                [0], [0],

                marker="o",

                color="none",

                markerfacecolor=self.colors[
                    "delivery"
                ],

                markeredgecolor="none",

                label="Delivery Customer"
            ),

            Line2D(

                [0], [0],

                marker="^",

                color="none",

                markerfacecolor=self.colors[
                    "pickup"
                ],

                markeredgecolor="none",

                label="Pickup Customer"
            ),

            Line2D(

                [0], [0],

                marker="s",

                color="none",

                markerfacecolor=self.colors[
                    "depot"
                ],

                markeredgecolor="none",

                label="Depot"
            )
        ]

        ax.legend(
            handles=legend,
            loc="best"
        )

        ax.set_title(
            f"{title} - {self.instance_name}"
        )

        ax.set_xlabel("X Coordinate")

        ax.set_ylabel("Y Coordinate")

        ax.set_aspect(
            "equal",
            adjustable="box"
        )

        ax.margins(0.12)

        ax.grid(
            alpha=0.2
        )

        return self.save_figure(
            fig,
            filename
        )

    def plot_initial_route(self):

        return self.plot_route_map(

            self.initial_solution,

            "Initial EFPRC Solution",

            "initial_route"
        )

    def plot_optimized_route(self):

        return self.plot_route_map(

            self.optimized_solution,

            f"Optimized {self.algorithm} Solution",

            "optimized_route"
        )

    # ==============================================
    # 10. Battery data
    # ==============================================

    def get_battery_data(self):

        battery_result = self.feasibility[
            "battery_result"
        ]

        drone_map = {

            drone["drone_id"]: drone

            for drone in self.instance["drones"]
        }

        rows = []

        for pair in battery_result["pair_results"]:

            pair_id = pair["pair_id"]

            drone = drone_map[pair_id]

            capacity = drone["energy_wh"]

            for sortie in pair["sortie_results"]:

                energy = sortie["total_energy"]

                rows.append({

                    "pair_id": pair_id,

                    "sortie_index": sortie[
                        "sortie_index"
                    ],

                    "energy": energy,

                    "capacity": capacity,

                    "utilization_percent": (
                        100 * energy / capacity
                    )
                })

        return rows

    # ==============================================
    # 11. Battery utilization chart
    # ==============================================

    def plot_battery_utilization(self):

        rows = self.get_battery_data()

        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        if not rows:

            ax.text(

                0.5,

                0.5,

                "No drone sorties in this solution",

                ha="center",

                va="center",

                transform=ax.transAxes
            )

            ax.set_axis_off()

            return self.save_figure(
                fig,
                "battery_utilization"
            )

        labels = [

            f"P{row['pair_id']}"
            f"-S{row['sortie_index']}"

            for row in rows
        ]

        values = [

            row["utilization_percent"]

            for row in rows
        ]

        colors = [

            self.colors["warning"]

            if value > 100

            else self.colors["drone"]

            for value in values
        ]

        bars = ax.bar(

            labels,

            values,

            color=colors
        )

        ax.axhline(

            100,

            color=self.colors["warning"],

            linestyle="--",

            label="Battery Capacity Limit"
        )

        ax.bar_label(

            bars,

            fmt="%.1f%%",

            padding=3,

            fontsize=9
        )

        ax.set_ylim(
            0,
            max(115, max(values) * 1.15)
        )

        ax.set_ylabel(
            "Battery Utilization (%)"
        )

        ax.set_xlabel(
            "Vehicle Pair and Sortie Index"
        )

        ax.set_title(

            f"Drone Battery Utilization"
            f" - {self.instance_name}"
        )

        ax.legend()

        ax.grid(
            axis="y",
            alpha=0.2
        )

        return self.save_figure(
            fig,
            "battery_utilization"
        )

    # ==============================================
    # 12. Customer assignment statistics
    # ==============================================

    def get_assignment_counts(self):

        counts = {

            "truck": 0,

            "drone": 0,

            "unserved": 0
        }

        for row in self.customer_report:

            mode = row["service_mode"]

            if mode not in counts:

                raise ValueError(
                    f"Unknown service mode: {mode}"
                )

            counts[mode] += 1

        return counts

    def plot_customer_assignment(self):

        counts = self.get_assignment_counts()

        labels = [

            "Truck",

            "Drone",

            "Unserved"
        ]

        values = [

            counts["truck"],

            counts["drone"],

            counts["unserved"]
        ]

        total = sum(values)

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        bars = ax.bar(

            labels,

            values,

            color=[

                self.colors["truck"],

                self.colors["drone"],

                self.colors["warning"]
            ],

            width=0.55
        )

        annotations = [

            f"{value} ({100 * value / total:.1f}%)"

            if total else "0"

            for value in values
        ]

        ax.bar_label(

            bars,

            labels=annotations,

            padding=5
        )

        ax.set_ylim(
            0,
            max(1, max(values) * 1.25)
        )

        ax.set_ylabel(
            "Number of Customers"
        )

        ax.set_title(

            f"Planned Customer Assignment"
            f" - {self.instance_name}"
        )

        ax.grid(
            axis="y",
            alpha=0.2
        )

        return self.save_figure(
            fig,
            "customer_assignment"
        )

    # ==============================================
    # 13. Generate all preliminary figures
    # ==============================================

    def generate_all(self):

        self.generated_files = []

        self.plot_convergence()

        self.plot_cost_breakdown()

        self.plot_execution_time()

        self.plot_initial_route()

        self.plot_optimized_route()

        self.plot_battery_utilization()

        self.plot_customer_assignment()

        return {

            "success": True,

            "figure_count": (
                len(self.generated_files) // 2
            ),

            "file_count": len(
                self.generated_files
            ),

            "files": list(
                self.generated_files
            ),

            "directory": self.output_directory
        }

    # ==============================================
    # 14. Report
    # ==============================================

    def print_report(self, result):

        print("\n" + "=" * 65)

        print("VISUALIZATION REPORT")

        print("=" * 65)

        print(
            "Algorithm:",
            self.algorithm
        )

        print(
            "Instance:",
            self.instance_name
        )

        print(
            "Figures:",
            result["figure_count"]
        )

        print(
            "Exported files:",
            result["file_count"]
        )

        print(
            "Directory:",
            result["directory"]
        )

        for path in result["files"]:

            print(

                path.name,

                "-",

                path.stat().st_size,

                "bytes"
            )

        print("=" * 65)


# ==================================================
# TESTS
# ==================================================

if __name__ == "__main__":

    ROOT = (
        Path(__file__).resolve().parent.parent
    )

    EXPERIMENT = (

        ROOT

        / "RESULTS"

        / "ACO_ALNS"

        / "Preliminary_S_N100"
    )

    visualizer = ExperimentVisualizer(
        EXPERIMENT
    )

    # TEST 1

    print("\n--- Data Loading Test ---")

    assert visualizer.algorithm == "ACO-ALNS"

    assert visualizer.instance_name == "S_N100"

    assert visualizer.summary[
        "customer_count"
    ] == 15

    print("Data loading passed!")

    # TEST 2

    print("\n--- Coordinate Test ---")

    coordinates = visualizer.get_coordinates()

    assert len(coordinates) == 16

    assert 0 in coordinates

    assert set(coordinates) == set(
        range(16)
    )

    print("Coordinate test passed!")

    # TEST 3

    print("\n--- Convergence Consistency Test ---")

    convergence = visualizer.convergence

    assert len(convergence) == 21

    costs = [

        row["best_cost"]

        for row in convergence
    ]

    assert all(

        costs[i] <= costs[i - 1] + 1e-9

        for i in range(1, len(costs))
    )

    assert math.isclose(

        costs[-1],

        visualizer.summary["final_cost"],

        abs_tol=1e-9
    )

    print("Convergence consistency passed!")

    # TEST 4

    print("\n--- Cost Breakdown Test ---")

    components = (

        "z_fixed",

        "z_truck",

        "z_drone",

        "z_fail_expected",

        "z_tw_penalty",

        "z_unserved_penalty"
    )

    for stage in ("initial", "optimized"):

        data = visualizer.costs[stage]

        total = sum(

            data[key]

            for key in components
        )

        assert math.isclose(

            total,

            data["z_total"],

            abs_tol=1e-9
        )

    print("Cost breakdown passed!")

    # TEST 5

    print("\n--- Timing Consistency Test ---")

    timing_components = (
        visualizer.get_timing_components()
    )

    assert all(

        value >= 0

        for value in timing_components.values()
    )

    assert math.isclose(

        sum(timing_components.values()),

        visualizer.timing["total_time"],

        abs_tol=1e-6
    )

    print("Timing consistency passed!")

    # TEST 6

    print("\n--- Battery Data Test ---")

    battery = visualizer.get_battery_data()

    assert len(battery) == 5

    assert all(

        0 <= row["utilization_percent"] <= 100 + 1e-9

        for row in battery
    )

    total_energy = sum(

        row["energy"]

        for row in battery
    )

    assert math.isclose(

        total_energy,

        visualizer.summary["drone_energy_wh"],

        abs_tol=1e-6
    )

    print("Battery data passed!")

    # TEST 7

    print("\n--- Customer Assignment Test ---")

    counts = (
        visualizer.get_assignment_counts()
    )

    assert counts["truck"] == 6

    assert counts["drone"] == 9

    assert counts["unserved"] == 0

    assert sum(counts.values()) == 15

    print("Customer assignment passed!")

    # TEST 8

    print("\n--- Route Customer Conservation Test ---")

    for solution in (

        visualizer.initial_solution,

        visualizer.optimized_solution
    ):

        customers = []

        for pair in solution["vehicle_pairs"]:

            customers.extend(

                node

                for node in pair["truck_route"]

                if node != 0
            )

            for sortie in pair["sorties"]:

                customers.extend(
                    sortie["customers"]
                )

        assert len(customers) == 15

        assert set(customers) == set(
            range(1, 16)
        )

    print("Route customer conservation passed!")

    # TEST 9

    print("\n--- Figure Generation Test ---")

    result = visualizer.generate_all()

    assert result["success"]

    assert result["figure_count"] == 7

    assert result["file_count"] == 14

    print("Figure generation passed!")

    # TEST 10

    print("\n--- Output File Test ---")

    for path in result["files"]:

        assert path.exists()

        assert path.stat().st_size > 0

    print("Output file test passed!")

    # TEST 11

    print("\n--- PNG Format Test ---")

    png_files = [

        path

        for path in result["files"]

        if path.suffix == ".png"
    ]

    assert len(png_files) == 7

    for path in png_files:

        with path.open("rb") as file:

            assert file.read(8) == (
                b"\x89PNG\r\n\x1a\n"
            )

    print("PNG format passed!")

    # TEST 12

    print("\n--- PDF Format Test ---")

    pdf_files = [

        path

        for path in result["files"]

        if path.suffix == ".pdf"
    ]

    assert len(pdf_files) == 7

    for path in pdf_files:

        with path.open("rb") as file:

            assert file.read(5) == b"%PDF-"

    print("PDF format passed!")

    # TEST 13

    print("\n--- CSV JSON Consistency Test ---")

    csv_data = visualizer.read_csv(
        "convergence_data.csv"
    )

    assert len(csv_data) == len(convergence)

    for csv_row, json_row in zip(
        csv_data,
        convergence
    ):

        assert int(

            csv_row["evaluation_index"]

        ) == json_row["evaluation_index"]

        assert math.isclose(

            float(csv_row["best_cost"]),

            json_row["best_cost"],

            abs_tol=1e-9
        )

    print("CSV JSON consistency passed!")

    # TEST 14

    print("\n--- Figure Resource Test ---")

    assert len(plt.get_fignums()) == 0

    print("Figure resources released!")

    print("\nALL VISUALIZATION TESTS PASSED!")

    visualizer.print_report(result)
