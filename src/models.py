from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property


@dataclass(frozen=True)
class Customer:

    customer_id: int
    x: float
    y: float
    customer_type: str
    weight: float
    time_window: tuple[float, float]
    service_time: float
    home_probabilities: tuple[float, ...]
    drone_eligible: bool = True

    def is_pickup(self):
        return self.customer_type == "pickup"

    def is_delivery(self):
        return self.customer_type == "delivery"
@dataclass(frozen=True)
class Truck:

    truck_id: int
    speed: float
    capacity: float
@dataclass(frozen=True)
class Drone:

    drone_id: int
    speed: float
    capacity: float
    max_range_km: float
    energy_wh: float
    launch_time: float
    recovery_time: float

@dataclass(frozen=True)
class Depot:

    depot_id: int
    x: float
    y: float
@dataclass(frozen=True)
class Instance:

    depot: Depot
    customers: tuple[Customer, ...]
    trucks: tuple[Truck, ...]
    drones: tuple[Drone, ...]

    vehicle_pair_count: int
    truck_distance_scale: float
    drone_distance_scale: float

    @property
    def customer_count(self):
        return len(self.customers)

    @cached_property
    def _customer_index(self):
        index = {}
        for customer in self.customers:
            index.setdefault(customer.customer_id, customer)
        return index

    def get_customer(self, customer_id):
        try:
            return self._customer_index[customer_id]
        except KeyError:
            raise KeyError(f"Customer {customer_id} not found") from None

@dataclass
class Sortie:

    def __deepcopy__(self, memo):
        clone = type(self).__new__(type(self))
        memo[id(self)] = clone
        # Preserve aliases, extra attributes and independent mutable lists.
        for key, value in self.__dict__.items():
            setattr(clone, key, deepcopy(value, memo))
        return clone

    sortie_index: int
    launch_node: int
    recovery_node: int
    customers: list[int]

    def get_route(self):
        return [
            self.launch_node,
            *self.customers,
            self.recovery_node
        ]
@dataclass
class VehiclePair:

    def __deepcopy__(self, memo):
        clone = type(self).__new__(type(self))
        memo[id(self)] = clone
        # Preserve aliases, extra attributes and independent mutable lists.
        for key, value in self.__dict__.items():
            setattr(clone, key, deepcopy(value, memo))
        return clone

    pair_id: int
    truck_route: list[int]
    sorties: list[Sortie]

    def get_truck_customers(self):

        return [
            node for node in self.truck_route
            if node != 0
        ]

    def get_drone_customers(self):

        customers = []

        for sortie in self.sorties:
            customers.extend(sortie.customers)

        return customers

@dataclass
class Solution:

    def __deepcopy__(self, memo):
        clone = type(self).__new__(type(self))
        memo[id(self)] = clone
        # Preserve aliases, extra attributes and independent mutable lists.
        for key, value in self.__dict__.items():
            setattr(clone, key, deepcopy(value, memo))
        return clone

    vehicle_pairs: list[VehiclePair]
    unserved_customers: list[int]

    def get_served_customers(self):

        customers = []

        for pair in self.vehicle_pairs:

            customers.extend(
                pair.get_truck_customers()
            )

            customers.extend(
                pair.get_drone_customers()
            )

        return customers

if __name__ == "__main__":

    customer = Customer(
        customer_id=14,
        x=4.63,
        y=1.03,
        customer_type="pickup",
        weight=7.37,
        time_window=(0, 480),
        service_time=10,
        home_probabilities=(1.0,) * 8

    )

    print("Customer ID:", customer.customer_id)
    print("Weight:", customer.weight)
    print("Is pickup:", customer.is_pickup())
    print("Is delivery:", customer.is_delivery())
    print("Probabilities:", customer.home_probabilities)
    truck = Truck(
        truck_id=1,
        speed=0.5,
        capacity=100
    )

    drone = Drone(
        drone_id=1,
        speed=1.0,
        capacity=9,
        max_range_km=12,
        energy_wh=500,
        launch_time=1,
        recovery_time=1
    )

    print("\n--- Truck ---")
    print("Truck ID:", truck.truck_id)
    print("Speed:", truck.speed)
    print("Capacity:", truck.capacity)

    print("\n--- Drone ---")
    print("Drone ID:", drone.drone_id)
    print("Speed:", drone.speed)
    print("Capacity:", drone.capacity)
    print("Battery:", drone.energy_wh)
    print("Max range:", drone.max_range_km)

    depot = Depot(
        depot_id=0,
        x=0.0,
        y=0.0
    )

    instance = Instance(
        depot=depot,
        customers=(customer,),
        trucks=(truck,),
        drones=(drone,),
        vehicle_pair_count=1,
        truck_distance_scale=1.2,
        drone_distance_scale=1.0
    )

    print("\n--- Instance ---")

    print("Depot ID:", instance.depot.depot_id)

    print("Customer count:",
          instance.customer_count)

    print("Vehicle pairs:",
          instance.vehicle_pair_count)

    print("Truck distance scale:",
          instance.truck_distance_scale)

    print("Drone distance scale:",
          instance.drone_distance_scale)

    found_customer = instance.get_customer(14)

    print("Found customer:",
          found_customer.customer_id)

    print("Customer weight:",
          found_customer.weight)
    sortie1 = Sortie(
        sortie_index=0,
        launch_node=11,
        recovery_node=2,
        customers=[14]
    )

    sortie2 = Sortie(
        sortie_index=1,
        launch_node=4,
        recovery_node=8,
        customers=[5, 3]
    )

    sortie3 = Sortie(
        sortie_index=2,
        launch_node=1,
        recovery_node=15,
        customers=[12]
    )

    pair = VehiclePair(
        pair_id=1,
        truck_route=[
            0, 7, 6, 9, 11, 2, 4,
            8, 1, 15, 13, 10, 0
        ],
        sorties=[sortie1, sortie2, sortie3]
    )

    solution = Solution(
        vehicle_pairs=[pair],
        unserved_customers=[]
    )

    print("\n--- Solution ---")

    print("Sortie 1:", sortie1.get_route())
    print("Sortie 2:", sortie2.get_route())
    print("Sortie 3:", sortie3.get_route())

    print("Truck customers:",
          pair.get_truck_customers())

    print("Drone customers:",
          pair.get_drone_customers())

    print("All served customers:",
          sorted(solution.get_served_customers()))

    print("Total served:",
          len(solution.get_served_customers()))

    print("Unserved:",
          solution.unserved_customers)