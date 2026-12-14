import math
from dataclasses import dataclass, field


EPS = 1e-9


@dataclass
class VehicleExecutionState:

    vehicle_id: int
    capacity: float
    current_node: int = 0
    current_time: float = 0.0
    current_load: float = 0.0
    total_distance: float = 0.0

    visited_nodes: list = field(default_factory=list)

    def __post_init__(self):

        self.validate_load(self.current_load)

        if not self.visited_nodes:
            self.visited_nodes.append(self.current_node)

    def validate_load(self, load):

        if not math.isfinite(load):
            raise ValueError("Invalid load")

        if not math.isfinite(self.capacity):
            raise ValueError("Invalid capacity")

        if self.capacity <= 0:
            raise ValueError("Invalid capacity")

        if load < -EPS or load > self.capacity + EPS:
            raise ValueError("Capacity violation")

    def update_load(self, change):

        new_load = self.current_load + change

        self.validate_load(new_load)

        self.current_load = max(0.0, new_load)

    def advance_time(self, duration):

        if not math.isfinite(duration) or duration < 0:
            raise ValueError("Invalid duration")

        self.current_time += duration

    def move_to(self, node, distance, speed):

        if not math.isfinite(distance) or distance < 0:
            raise ValueError("Invalid distance")

        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("Invalid speed")

        duration = distance / speed

        self.advance_time(duration)

        self.current_node = node
        self.total_distance += distance
        self.visited_nodes.append(node)

        return duration


@dataclass
class TruckExecutionState(VehicleExecutionState):

    drone_onboard: bool = True


@dataclass
class DroneExecutionState(VehicleExecutionState):

    battery_capacity: float = 500.0
    remaining_battery: float = 500.0
    total_energy_consumed: float = 0.0
    sortie_distance: float = 0.0

    empty_weight: float = 15.0
    energy_factor: float = 0.97

    airborne: bool = False

    active_sortie: int | None = None
    recovery_node: int | None = None

    def __post_init__(self):

        super().__post_init__()

        if (
            not math.isfinite(self.battery_capacity)
            or self.battery_capacity <= 0
        ):
            raise ValueError("Invalid battery capacity")

        if not (
            0 <= self.remaining_battery
            <= self.battery_capacity
        ):
            raise ValueError("Invalid battery level")

    def calculate_energy(self, duration):

        if not math.isfinite(duration) or duration < 0:
            raise ValueError("Invalid duration")

        return (
            self.energy_factor
            * (self.empty_weight + self.current_load)
            * duration
        )

    def consume_energy(self, duration):

        energy = self.calculate_energy(duration)

        if energy > self.remaining_battery + EPS:
            raise ValueError("Insufficient battery")

        self.remaining_battery = max(
            0.0,
            self.remaining_battery - energy
        )

        self.total_energy_consumed += energy

        return energy

    def replace_battery(self):

        if self.airborne:
            raise ValueError(
                "Cannot replace battery during flight"
            )

        self.remaining_battery = self.battery_capacity

    def launch(
        self,
        sortie_index,
        launch_node,
        recovery_node,
        payload,
        launch_time
    ):

        if self.airborne:
            raise ValueError("Drone already airborne")

        if launch_node == recovery_node:
            raise ValueError("Invalid sortie")

        if launch_node == 0 or recovery_node == 0:
            raise ValueError("Depot operation prohibited")

        if self.current_node != launch_node:
            raise ValueError("Incorrect launch location")

        if (
            not math.isfinite(launch_time)
            or launch_time < self.current_time
        ):
            raise ValueError("Invalid launch time")

        self.validate_load(payload)

        self.replace_battery()

        self.current_time = launch_time
        self.current_load = payload

        self.active_sortie = sortie_index
        self.recovery_node = recovery_node
        self.airborne = True
        self.sortie_distance = 0.0

    def move_to(self, node, distance, speed):

        if not self.airborne:
            raise ValueError("Drone is not airborne")

        if not math.isfinite(distance) or distance < 0:
            raise ValueError("Invalid distance")

        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("Invalid speed")

        duration = distance / speed

        self.consume_energy(duration)

        result = super().move_to(
            node,
            distance,
            speed
        )

        self.sortie_distance += distance

        return result

    def hover(self, duration):

        if not self.airborne:
            raise ValueError("Drone is not airborne")

        energy = self.consume_energy(duration)

        self.advance_time(duration)

        return energy

    def perform_service(self, duration, load_change):

        if not self.airborne:
            raise ValueError("Drone is not airborne")

        self.validate_load(
            self.current_load + load_change
        )

        energy = self.consume_energy(duration)

        self.advance_time(duration)

        self.update_load(load_change)

        return energy

    def recover(self, node, recovery_time):

        if not self.airborne:
            raise ValueError("Drone is not airborne")

        if node != self.recovery_node:
            raise ValueError("Incorrect recovery node")

        if self.current_node != node:
            raise ValueError("Drone has not arrived")

        if (
            not math.isfinite(recovery_time)
            or recovery_time < self.current_time
        ):
            raise ValueError("Invalid recovery time")

        waiting_time = recovery_time - self.current_time

        if waiting_time > 0:
            self.hover(waiting_time)

        returned_payload = self.current_load

        self.current_load = 0.0
        self.airborne = False
        self.active_sortie = None
        self.recovery_node = None

        return returned_payload


if __name__ == "__main__":

    def expect_error(function):

        try:
            function()
        except ValueError:
            return

        raise AssertionError("Expected ValueError")


    truck = TruckExecutionState(
        vehicle_id=1,
        capacity=100.0,
        current_load=50.0
    )

    drone = DroneExecutionState(
        vehicle_id=1,
        capacity=9.0,
        battery_capacity=500.0,
        remaining_battery=500.0
    )


    print("\n--- Truck Initialization Test ---")

    assert truck.current_node == 0
    assert truck.current_time == 0
    assert truck.current_load == 50
    assert truck.drone_onboard is True

    print("Truck initialization passed!")


    print("\n--- Truck Movement Test ---")

    duration = truck.move_to(4, 2.0, 0.5)

    assert duration == 4.0
    assert truck.current_time == 4.0
    assert truck.current_node == 4
    assert truck.total_distance == 2.0
    assert truck.visited_nodes == [0, 4]

    print("Truck movement passed!")


    print("\n--- Load Update Test ---")

    truck.update_load(-5.0)

    assert truck.current_load == 45.0

    truck.update_load(3.0)

    assert truck.current_load == 48.0

    print("Load update passed!")


    print("\n--- Capacity Violation Test ---")

    expect_error(
        lambda: truck.update_load(100.0)
    )

    assert truck.current_load == 48.0

    print("Capacity violation rejected!")


    print("\n--- Drone Initialization Test ---")

    assert drone.remaining_battery == 500.0
    assert drone.airborne is False
    assert drone.active_sortie is None

    print("Drone initialization passed!")


    print("\n--- Drone Launch Test ---")

    # Truck finishes service at node 4.

    truck.advance_time(10.0)

    # Launch preparation takes one minute.

    truck.advance_time(1.0)

    # Drone is carried to the launch location.

    drone.current_node = truck.current_node

    drone.launch(
        sortie_index=1,
        launch_node=4,
        recovery_node=8,
        payload=3.0,
        launch_time=truck.current_time
    )

    truck.update_load(
        -(drone.empty_weight + drone.current_load)
    )

    truck.drone_onboard = False

    assert drone.airborne is True
    assert drone.current_load == 3.0
    assert drone.current_time == 15.0
    assert drone.active_sortie == 1

    assert truck.current_load == 30.0

    print("Drone launch passed!")


    print("\n--- Flight Energy Test ---")

    expected_energy = 0.97 * 18.0 * 2.0

    drone.move_to(5, 2.0, 1.0)

    assert drone.current_node == 5
    assert drone.current_time == 17.0

    assert abs(
        drone.remaining_battery
        - (500.0 - expected_energy)
    ) < EPS

    print("Flight energy passed!")


    print("\n--- Drone Service Test ---")

    expected_energy = 0.97 * 18.0 * 10.0

    energy = drone.perform_service(
        duration=10.0,
        load_change=-2.0
    )

    assert abs(energy - expected_energy) < EPS

    assert drone.current_load == 1.0
    assert drone.current_time == 27.0

    print("Drone service passed!")


    print("\n--- Failed Service Test ---")

    previous_energy = drone.remaining_battery
    previous_time = drone.current_time
    previous_load = drone.current_load

    drone.perform_service(
        duration=0.0,
        load_change=0.0
    )

    assert drone.remaining_battery == previous_energy
    assert drone.current_time == previous_time
    assert drone.current_load == previous_load

    print("Failed service passed!")


    print("\n--- Hover Energy Test ---")

    expected_energy = 0.97 * 16.0 * 2.0

    energy = drone.hover(2.0)

    assert abs(energy - expected_energy) < EPS
    assert drone.current_time == 29.0

    print("Hover energy passed!")


    print("\n--- Battery Violation Test ---")

    previous_energy = drone.remaining_battery
    previous_time = drone.current_time

    expect_error(
        lambda: drone.hover(1000.0)
    )

    assert drone.remaining_battery == previous_energy
    assert drone.current_time == previous_time

    print("Battery violation rejected!")


    print("\n--- Battery Replacement Restriction ---")

    expect_error(drone.replace_battery)

    print("Airborne battery replacement rejected!")


    print("\n--- Drone Recovery Test ---")

    drone.move_to(8, 1.0, 1.0)

    truck.move_to(8, 3.0, 0.5)

    recovery_time = max(
        truck.current_time,
        drone.current_time
    )

    returned_payload = drone.recover(
        node=8,
        recovery_time=recovery_time
    )

    truck.advance_time(
        recovery_time - truck.current_time
    )

    truck.advance_time(1.0)
    drone.advance_time(1.0)

    truck.update_load(
        drone.empty_weight + returned_payload
    )

    truck.drone_onboard = True

    assert returned_payload == 1.0
    assert drone.airborne is False
    assert drone.active_sortie is None
    assert drone.current_load == 0.0
    assert truck.current_load == 46.0

    assert truck.current_time == drone.current_time

    print("Drone recovery passed!")


    print("\n--- Battery Reset Test ---")

    previous_total_energy = drone.total_energy_consumed

    drone.replace_battery()

    assert drone.remaining_battery == 500.0

    assert (
        drone.total_energy_consumed
        == previous_total_energy
    )

    print("Battery reset passed!")


    print("\n--- Invalid Operation Test ---")

    expect_error(
        lambda: drone.move_to(5, 1.0, 1.0)
    )

    expect_error(
        lambda: truck.advance_time(-5.0)
    )

    expect_error(
        lambda: truck.move_to(2, 1.0, 0.0)
    )

    print("Invalid operations rejected!")


    print("\n--- Final Execution State ---")

    print("Truck:", truck)
    print("Drone:", drone)

    print("\nALL EXECUTION STATE TESTS PASSED!")