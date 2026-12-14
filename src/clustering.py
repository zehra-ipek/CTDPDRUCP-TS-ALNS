from time_budget import check_active_budget

import math
import random

from models import Instance
from config import Config


class CustomerClustering:

    EPSILON = 1e-9

    def __init__(
        self,
        instance: Instance,
        config: Config,
        seed=0
    ):

        self.instance = instance
        self.config = config

        self.random = random.Random(seed)

        self.k = instance.vehicle_pair_count

        self.max_iterations = config.get(
            "etprc",
            "max_iter_kmeans"
        )

        self.drone_empty_weight = config.get(
            "vehicle",
            "drone_empty_weight"
        )

        self.customer_map = {
            customer.customer_id: customer
            for customer in instance.customers
        }

        self.truck_map = {
            truck.truck_id: truck
            for truck in instance.trucks
        }

        self.pair_ids = list(
            range(1, self.k + 1)
        )

        self.delivery_limits = {
            pair_id: (
                self.truck_map[pair_id].capacity
                - self.drone_empty_weight
            )
            for pair_id in self.pair_ids
        }

    # 1. Squared Euclidean distance

    def squared_distance(self, point_a, point_b):

        dx = point_a[0] - point_b[0]

        dy = point_a[1] - point_b[1]

        return dx * dx + dy * dy

    # 2. Customer coordinates

    def get_coordinates(self, customer_id):

        customer = self.customer_map[customer_id]

        return customer.x, customer.y

    # 3. Initialize centroids

    def initialize_centroids(self):

        customer_ids = sorted(
            self.customer_map
        )

        if self.k <= 0:

            raise ValueError(
                "Invalid number of vehicle pairs"
            )

        if len(customer_ids) < self.k:

            raise ValueError(
                "More clusters than customers"
            )

        selected = self.random.sample(
            customer_ids,
            self.k
        )

        return {
            pair_id: self.get_coordinates(customer_id)

            for pair_id, customer_id in zip(
                self.pair_ids,
                selected
            )
        }

    # 4. Assign customers to nearest centroid

    def assign_customers(self, centroids):

        clusters = {
            pair_id: []
            for pair_id in self.pair_ids
        }

        for customer_id in sorted(self.customer_map):

            check_active_budget()
            coordinates = self.get_coordinates(
                customer_id
            )

            nearest_pair = min(
                self.pair_ids,
                key=lambda pair_id: (
                    self.squared_distance(
                        coordinates,
                        centroids[pair_id]
                    ),
                    pair_id
                )
            )

            clusters[nearest_pair].append(
                customer_id
            )

        return clusters

    # 5. Calculate cluster centroid

    def calculate_centroid(self, customer_ids):

        if not customer_ids:

            raise ValueError(
                "Cannot calculate empty centroid"
            )

        coordinates = [
            self.get_coordinates(customer_id)
            for customer_id in customer_ids
        ]

        mean_x = sum(
            point[0] for point in coordinates
        ) / len(coordinates)

        mean_y = sum(
            point[1] for point in coordinates
        ) / len(coordinates)

        return mean_x, mean_y

    # 6. Repair empty clusters

    def repair_empty_clusters(
        self,
        clusters,
        centroids
    ):

        for pair_id in self.pair_ids:

            check_active_budget()
            if clusters[pair_id]:

                continue

            donor_candidates = [

                donor_id

                for donor_id in self.pair_ids

                if len(clusters[donor_id]) > 1
            ]

            if not donor_candidates:

                raise ValueError(
                    "Empty cluster cannot be repaired"
                )

            donor_id = max(
                donor_candidates,
                key=lambda item: len(clusters[item])
            )

            farthest_customer = max(

                clusters[donor_id],

                key=lambda customer_id: (
                    self.squared_distance(
                        self.get_coordinates(customer_id),
                        centroids[donor_id]
                    )
                )
            )

            clusters[donor_id].remove(
                farthest_customer
            )

            clusters[pair_id].append(
                farthest_customer
            )

            centroids[pair_id] = (
                self.get_coordinates(
                    farthest_customer
                )
            )

            centroids[donor_id] = (
                self.calculate_centroid(
                    clusters[donor_id]
                )
            )

        return clusters

    # 7. Calculate cluster delivery load

    def calculate_delivery_load(
        self,
        customer_ids
    ):

        return sum(

            self.customer_map[customer_id].weight

            for customer_id in customer_ids

            if self.customer_map[
                customer_id
            ].is_delivery()
        )

    # 8. Calculate cluster pickup load

    def calculate_pickup_load(
        self,
        customer_ids
    ):

        return sum(

            self.customer_map[customer_id].weight

            for customer_id in customer_ids

            if self.customer_map[
                customer_id
            ].is_pickup()
        )

    # 9. Repair delivery capacity violations

    def balance_delivery_loads(
        self,
        clusters,
        centroids
    ):

        moves = []

        violations = []

        loads = {
            pair_id: self.calculate_delivery_load(
                clusters[pair_id]
            )
            for pair_id in self.pair_ids
        }

        for pair_id in self.pair_ids:

            check_active_budget()
            limit = self.delivery_limits[pair_id]

            while loads[pair_id] > limit + self.EPSILON:

                check_active_budget()
                delivery_customers = [

                    customer_id

                    for customer_id in clusters[pair_id]

                    if self.customer_map[
                        customer_id
                    ].is_delivery()
                ]

                delivery_customers.sort(

                    key=lambda customer_id: (
                        self.squared_distance(
                            self.get_coordinates(customer_id),
                            centroids[pair_id]
                        )
                    ),

                    reverse=True
                )

                moved = False

                for customer_id in delivery_customers:

                    check_active_budget()
                    weight = self.customer_map[
                        customer_id
                    ].weight

                    candidate_pairs = [

                        target_id

                        for target_id in self.pair_ids

                        if target_id != pair_id

                        and loads[target_id] + weight
                        <= self.delivery_limits[target_id]
                        + self.EPSILON
                    ]

                    if not candidate_pairs:

                        continue

                    target_id = min(

                        candidate_pairs,

                        key=lambda item: (
                            self.squared_distance(
                                self.get_coordinates(
                                    customer_id
                                ),
                                centroids[item]
                            )
                        )
                    )

                    clusters[pair_id].remove(
                        customer_id
                    )

                    clusters[target_id].append(
                        customer_id
                    )

                    loads[pair_id] -= weight

                    loads[target_id] += weight

                    for changed_id in (
                        pair_id,
                        target_id
                    ):

                        check_active_budget()
                        if clusters[changed_id]:

                            centroids[changed_id] = (
                                self.calculate_centroid(
                                    clusters[changed_id]
                                )
                            )

                    moves.append({
                        "customer_id": customer_id,
                        "from_pair": pair_id,
                        "to_pair": target_id,
                        "weight": weight
                    })

                    moved = True

                    break

                if not moved:

                    break

        for pair_id in self.pair_ids:

            check_active_budget()
            if (
                loads[pair_id]
                > self.delivery_limits[pair_id]
                + self.EPSILON
            ):

                violations.append({
                    "reason": "Cluster delivery overload",
                    "pair_id": pair_id,
                    "delivery_load": loads[pair_id],
                    "capacity": self.delivery_limits[
                        pair_id
                    ]
                })

        return {
            "feasible": len(violations) == 0,
            "clusters": clusters,
            "delivery_loads": loads,
            "moves": moves,
            "violations": violations
        }

    # 10. Validate customer partition

    def validate_partition(self, clusters):

        assigned = [

            customer_id

            for customers in clusters.values()

            for customer_id in customers
        ]

        expected = set(
            self.customer_map
        )

        assigned_set = set(assigned)

        return (
            assigned_set == expected

            and len(assigned) == len(expected)
        )

    # 11. Main clustering algorithm

    def run(self, tolerance=1e-6):

        check_active_budget()
        centroids = self.initialize_centroids()

        clusters = {}

        converged = False

        iteration_count = 0

        for iteration in range(
            self.max_iterations
        ):

            check_active_budget()
            iteration_count = iteration + 1

            previous_centroids = centroids.copy()

            clusters = self.assign_customers(
                centroids
            )

            clusters = self.repair_empty_clusters(
                clusters,
                centroids
            )

            new_centroids = {

                pair_id: self.calculate_centroid(
                    clusters[pair_id]
                )

                for pair_id in self.pair_ids
            }

            max_shift = max(

                math.sqrt(
                    self.squared_distance(
                        previous_centroids[pair_id],
                        new_centroids[pair_id]
                    )
                )

                for pair_id in self.pair_ids
            )

            centroids = new_centroids

            if max_shift <= tolerance:

                converged = True

                break

        # Capacity repair after K-means

        balance_result = self.balance_delivery_loads(
            clusters,
            centroids
        )

        clusters = balance_result["clusters"]

        partition_valid = self.validate_partition(
            clusters
        )

        cluster_results = []

        for pair_id in self.pair_ids:

            check_active_budget()
            customer_ids = sorted(
                clusters[pair_id]
            )

            clusters[pair_id] = customer_ids

            delivery_load = (
                self.calculate_delivery_load(
                    customer_ids
                )
            )

            pickup_load = (
                self.calculate_pickup_load(
                    customer_ids
                )
            )

            cluster_results.append({
                "pair_id": pair_id,
                "customers": customer_ids,
                "customer_count": len(customer_ids),
                "centroid": (
                    centroids[pair_id]
                    if customer_ids
                    else None
                ),
                "delivery_load": delivery_load,
                "pickup_load": pickup_load,
                "delivery_limit": self.delivery_limits[
                    pair_id
                ]
            })

        return {
            "feasible": (
                partition_valid
                and balance_result["feasible"]
            ),
            "partition_valid": partition_valid,
            "converged": converged,
            "iterations": iteration_count,
            "clusters": clusters,
            "cluster_results": cluster_results,
            "balance_moves": balance_result["moves"],
            "violations": balance_result["violations"]
        }

    # 12. Print clustering report

    def print_report(self, result):

        print("\n" + "=" * 50)

        print("CUSTOMER CLUSTERING REPORT")

        print("=" * 50)

        print("Feasible:", result["feasible"])

        print("Converged:", result["converged"])

        print("Iterations:", result["iterations"])

        print(
            "Partition valid:",
            result["partition_valid"]
        )

        for cluster in result["cluster_results"]:

            print("\nPair:", cluster["pair_id"])

            print("Customers:", cluster["customers"])

            print("Count:", cluster["customer_count"])

            print("Centroid:", cluster["centroid"])

            print(
                "Delivery load:",
                round(cluster["delivery_load"], 4)
            )

            print(
                "Pickup load:",
                round(cluster["pickup_load"], 4)
            )

            print(
                "Delivery limit:",
                cluster["delivery_limit"]
            )

        print(
            "\nBalance moves:",
            result["balance_moves"]
        )

        print("Violations:", result["violations"])

        print("=" * 50)


# ==================================================
# TESTS
# ==================================================

if __name__ == "__main__":

    from pathlib import Path
    from dataclasses import replace

    from data_loader import load_instance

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

    config = Config(
        experiment / "config_used.json"
    )

    clustering = CustomerClustering(
        instance,
        config,
        seed=0
    )

    # TEST 1: Distance calculation

    print("\n--- Distance Test ---")

    assert clustering.squared_distance(
        (0, 0),
        (3, 4)
    ) == 25

    print("Distance test passed!")

    # TEST 2: Centroid calculation

    print("\n--- Centroid Test ---")

    centroid = clustering.calculate_centroid(
        [1, 2]
    )

    assert abs(centroid[0] - 2.36) < 1e-9

    assert abs(centroid[1] - 1.935) < 1e-9

    print("Centroid test passed!")

    # TEST 3: Reference clustering

    print("\n--- Reference Clustering Test ---")

    result = clustering.run()

    clustering.print_report(result)

    assert result["feasible"] is True

    assert result["partition_valid"] is True

    assert len(result["clusters"]) == 1

    assert len(result["clusters"][1]) == 15

    assert abs(
        result["cluster_results"][0]["delivery_load"]
        - 27.29
    ) < 1e-9

    assert abs(
        result["cluster_results"][0]["pickup_load"]
        - 38.39
    ) < 1e-9

    print("Reference clustering passed!")

    # TEST 4: Multiple vehicle pairs

    print("\n--- Multiple Clusters Test ---")

    truck = instance.trucks[0]

    drone = instance.drones[0]

    multi_instance = replace(
        instance,
        vehicle_pair_count=3,
        trucks=tuple(
            replace(truck, truck_id=i)
            for i in range(1, 4)
        ),
        drones=tuple(
            replace(drone, drone_id=i)
            for i in range(1, 4)
        )
    )

    multi_clustering = CustomerClustering(
        multi_instance,
        config,
        seed=0
    )

    multi_result = multi_clustering.run()

    multi_clustering.print_report(
        multi_result
    )

    assert multi_result["feasible"] is True

    assert len(multi_result["clusters"]) == 3

    assert all(
        multi_result["clusters"].values()
    )

    assert sum(
        len(customers)

        for customers in
        multi_result["clusters"].values()
    ) == 15

    print("Multiple clusters passed!")

    # TEST 5: Empty cluster repair

    print("\n--- Empty Cluster Repair Test ---")

    empty_clusters = {
        1: list(range(1, 16)),
        2: [],
        3: []
    }

    centroids = {
        1: multi_clustering.calculate_centroid(
            empty_clusters[1]
        ),
        2: (0.0, 0.0),
        3: (0.0, 0.0)
    }

    repaired = (
        multi_clustering.repair_empty_clusters(
            empty_clusters,
            centroids
        )
    )

    assert all(repaired.values())

    assert multi_clustering.validate_partition(
        repaired
    )

    print("Empty cluster repair passed!")

    # TEST 6: Delivery load balancing

    print("\n--- Delivery Load Balancing Test ---")

    balance_instance = replace(
        multi_instance,
        trucks=tuple(
            replace(truck, truck_id=i, capacity=30.0)
            for i in range(1, 4)
        )
    )

    balance_clustering = CustomerClustering(
        balance_instance,
        config,
        seed=0
    )

    overloaded_clusters = {
        1: list(range(1, 9)),
        2: [9, 10, 11],
        3: [12, 13, 14, 15]
    }

    centroids = {

        pair_id: balance_clustering.calculate_centroid(
            customers
        )

        for pair_id, customers
        in overloaded_clusters.items()
    }

    balance_result = (
        balance_clustering.balance_delivery_loads(
            overloaded_clusters,
            centroids
        )
    )

    print("Moves:", balance_result["moves"])

    print("Loads:", balance_result["delivery_loads"])

    assert balance_result["feasible"] is True

    assert len(balance_result["moves"]) > 0

    assert all(

        load <= 15.0 + 1e-9

        for load in
        balance_result["delivery_loads"].values()
    )

    assert balance_clustering.validate_partition(
        balance_result["clusters"]
    )

    print("Delivery load balancing passed!")

    # TEST 7: Insufficient capacity

    print("\n--- Insufficient Capacity Test ---")

    small_instance = replace(
        instance,
        trucks=(
            replace(truck, capacity=30.0),
        )
    )

    small_clustering = CustomerClustering(
        small_instance,
        config,
        seed=0
    )

    small_result = small_clustering.run()

    assert small_result["feasible"] is False

    assert len(small_result["violations"]) > 0

    assert small_result["partition_valid"] is True

    print("Insufficient capacity correctly detected!")

    # TEST 8: Reproducibility

    print("\n--- Reproducibility Test ---")

    first = CustomerClustering(
        multi_instance,
        config,
        seed=42
    ).run()

    second = CustomerClustering(
        multi_instance,
        config,
        seed=42
    ).run()

    assert first["clusters"] == second["clusters"]

    print("Reproducibility passed!")

    print("\nALL CLUSTERING TESTS PASSED!")
