import math

from models import Instance


class DistanceMatrix:

    def __init__(
            self,
            instance: Instance,
            truck_metric: str = "euclidean"
    ):

        self.instance = instance
        if truck_metric not in ("euclidean", "manhattan"):
            raise ValueError("Invalid truck distance metric")

        self.truck_metric = truck_metric

        self.nodes = {
            instance.depot.depot_id: instance.depot
        }

        for customer in instance.customers:
            self.nodes[customer.customer_id] = customer

        self.truck_matrix = {}
        self.drone_matrix = {}

        self.build_matrices()

    def build_matrices(self):

        for i, node_i in self.nodes.items():

            for j, node_j in self.nodes.items():

                dx = node_i.x - node_j.x
                dy = node_i.y - node_j.y

                euclidean = math.hypot(dx, dy)

                manhattan = abs(dx) + abs(dy)

                if self.truck_metric == "manhattan":
                    truck_distance = manhattan
                else:
                    truck_distance = euclidean

                self.truck_matrix[i, j] = (
                    truck_distance
                    * self.instance.truck_distance_scale
                )

                self.drone_matrix[i, j] = (
                    euclidean
                    * self.instance.drone_distance_scale
                )

    def truck_distance(self, i, j):

        return self.truck_matrix[i, j]

    def drone_distance(self, i, j):

        return self.drone_matrix[i, j]

    def truck_route_distance(self, route):

        return sum(
            self.truck_distance(i, j)
            for i, j in zip(route, route[1:])
        )

    def drone_route_distance(self, route):

        return sum(
            self.drone_distance(i, j)
            for i, j in zip(route, route[1:])
        )
if __name__ == "__main__":

    from pathlib import Path
    from data_loader import load_instance, load_solution
    from config import Config

    ROOT = Path(__file__).resolve().parent.parent

    experiment = (
        ROOT
        / "DATA"
        / "Parameter Settings"
        / "S_N100"
    )

    instance = load_instance(
        experiment / "instance_used.json"
    )

    solution = load_solution(
        experiment / "solution_detail.json"
    )

    config = Config(
        experiment / "config_used.json"
    )

    matrix = DistanceMatrix(instance)

    print("--- Distance Matrix ---")

    print("Node count:", len(matrix.nodes))

    print("Truck matrix size:",
          len(matrix.truck_matrix))

    print("Drone matrix size:",
          len(matrix.drone_matrix))

    total_truck_distance = sum(
        matrix.truck_route_distance(pair.truck_route)
        for pair in solution.vehicle_pairs
    )

    truck_cost = (
        total_truck_distance *
        config.get("cost", "truck_cost_per_km")
    )

    print("\n--- Truck Results ---")

    print("Total distance:",
          round(total_truck_distance, 6))

    print("Truck cost:",
          round(truck_cost, 6))

    print("\n--- Drone Results ---")

    for pair in solution.vehicle_pairs:

        for sortie in pair.sorties:

            distance = matrix.drone_route_distance(
                sortie.get_route()
            )

            print("Sortie:", sortie.get_route(),
                  "Distance:", round(distance, 6))
    print("\n--- Metric Comparison ---")

    for metric in ["euclidean", "manhattan"]:

        test_matrix = DistanceMatrix(
            instance,
            truck_metric=metric
        )

        total_distance = sum(
            test_matrix.truck_route_distance(
                pair.truck_route
            )
            for pair in solution.vehicle_pairs
        )

        cost = total_distance * config.get(
            "cost", "truck_cost_per_km"
        )

        print(
            metric,
            "Distance:", round(total_distance, 6),
            "Cost:", round(cost, 6)
        )