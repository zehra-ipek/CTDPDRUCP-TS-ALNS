import json
from pathlib import Path
from preprocessing import (
    normalize_customers,
    validate_customers
)
from models import (
    Customer,
    Truck,
    Drone,
    Depot,
    Instance,
    Sortie,
    VehiclePair,
    Solution
)


def load_instance(file_path):

    with open(file_path, "r") as file:
        data = json.load(file)

    # 1. Load depot

    depot = Depot(
        depot_id=data["depot_id"],
        x=data["depot"]["x"],
        y=data["depot"]["y"]
    )

    # 2. Load customers

    customers = []


    normalized_customers = normalize_customers(
        data["customers"]
    )

    validate_customers(normalized_customers)

    for item in normalized_customers:


        customer = Customer(
            customer_id=item["customer_id"],
            x=item["x"],
            y=item["y"],
            customer_type=item["customer_type"],
            weight=item["weight"],
            time_window=(
                float(item["time_window"][0]),
                float(item["time_window"][1])
            ),
            service_time=item["service_time"],
            home_probabilities=tuple(
                item["home_probabilities"]
            ),
            drone_eligible=item.get(
                "drone_eligible",
                float(item["weight"]) <= 5.0
            )

        )

        customers.append(customer)

    # 3. Load trucks

    trucks = []

    for item in data["trucks"]:

        truck = Truck(
            truck_id=item["truck_id"],
            speed=item["speed"],
            capacity=item["capacity"]
        )

        trucks.append(truck)

    # 4. Load drones

    drones = []

    for item in data["drones"]:

        drone = Drone(
            drone_id=item["drone_id"],
            speed=item["speed"],
            capacity=item["capacity"],
            max_range_km=item["max_range_km"],
            energy_wh=item["energy_wh"],
            launch_time=item["launch_time"],
            recovery_time=item["recovery_time"]
        )

        drones.append(drone)

    # 5. Create instance

    return Instance(
        depot=depot,
        customers=tuple(customers),
        trucks=tuple(trucks),
        drones=tuple(drones),
        vehicle_pair_count=data["vehicle_pair_count"],
        truck_distance_scale=data["truck_distance_scale"],
        drone_distance_scale=data["drone_distance_scale"]
    )
def load_solution(file_path):

    with open(file_path, "r") as file:
        data = json.load(file)

    vehicle_pairs = []

    for item in data["vehicle_pairs"]:

        sorties = []

        for sortie_data in item["sorties"]:

            sortie = Sortie(
                sortie_index=sortie_data["sortie_index"],
                launch_node=sortie_data["launch_node"],
                recovery_node=sortie_data["recovery_node"],
                customers=list(sortie_data["customers"])
            )

            sorties.append(sortie)

        pair = VehiclePair(
            pair_id=item["pair_id"],
            truck_route=list(item["truck_route"]),
            sorties=sorties
        )

        vehicle_pairs.append(pair)

    return Solution(
        vehicle_pairs=vehicle_pairs,
        unserved_customers=list(data["unserved_customers"])
    )
if __name__ == "__main__":

    ROOT = Path(__file__).resolve().parent.parent

    instance_path = (
        ROOT
        / "DATA"
        / "Parameter Settings"
        / "S_N100"
        / "instance_used.json"
    )

    instance = load_instance(instance_path)

    print("--- Instance Information ---")

    print("Customer count:",
          instance.customer_count)

    print("Vehicle pairs:",
          instance.vehicle_pair_count)

    print("Truck count:", len(instance.trucks))

    print("Drone count:", len(instance.drones))

    pickups = sum(
        customer.is_pickup()
        for customer in instance.customers
    )

    deliveries = sum(
        customer.is_delivery()
        for customer in instance.customers
    )

    print("Pickup customers:", pickups)
    print("Delivery customers:", deliveries)

    customer = instance.get_customer(14)

    print("\n--- Customer 14 ---")
    print("Type:", customer.customer_type)
    print("Weight:", customer.weight)
    print("Coordinates:", customer.x, customer.y)
    solution_path = (
        ROOT
        / "DATA"
        / "Parameter Settings"
        / "S_N100"
        / "solution_detail.json"
    )

    solution = load_solution(solution_path)

    print("\n--- Solution Information ---")

    print("Vehicle pairs:",
          len(solution.vehicle_pairs))

    for pair in solution.vehicle_pairs:

        print("Pair ID:", pair.pair_id)
        print("Truck route:", pair.truck_route)
        print("Sortie count:", len(pair.sorties))

        for sortie in pair.sorties:
            print("Drone route:", sortie.get_route())

    print("Served customers:",
          sorted(solution.get_served_customers()))

    print("Total served:",
          len(solution.get_served_customers()))

    print("Unserved customers:",
          solution.unserved_customers)