import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class ServiceEvent:

    customer_id: int
    arrival_time: float
    time_slot: int
    presence_probability: float
    present: bool
    service_duration: float
    departure_time: float
    load_before: float
    load_after: float
    load_change: float
    capacity_feasible: bool
    requires_replanning: bool


class OnlineExecution:

    def __init__(self, instance, config, seed=0):

        self.instance = instance
        self.config = config
        self.seed = seed

        self.reset()

    def reset(self):

        self.rng = random.Random(self.seed)

        self.events = []

        self.successful_customers = set()
        self.failed_customers = set()
        self.attempted_customers = set()

    def get_time_slot(self, arrival_time):

        if not math.isfinite(arrival_time):
            raise ValueError("Invalid arrival time")

        if arrival_time < 0 or arrival_time > 480:
            raise ValueError("Arrival outside planning horizon")

        return min(int(arrival_time // 60), 7)

    def get_presence_probability(
        self,
        customer_id,
        arrival_time
    ):

        customer = self.instance.get_customer(customer_id)

        slot = self.get_time_slot(arrival_time)

        if self.config.data.get("deterministic", False):
            return 1.0

        probability = float(
            customer.home_probabilities[slot]
        )

        if not 0.0 <= probability <= 1.0:
            raise ValueError("Invalid presence probability")

        return probability

    def execute_service(
        self,
        customer_id,
        arrival_time,
        current_load,
        capacity,
        forced_presence=None
    ):

        if customer_id in self.attempted_customers:
            raise ValueError("Customer already attempted")

        if not math.isfinite(current_load):
            raise ValueError("Invalid vehicle load")

        if not math.isfinite(capacity) or capacity <= 0:
            raise ValueError("Invalid vehicle capacity")

        if current_load < 0 or current_load > capacity:
            raise ValueError("Invalid initial vehicle load")

        customer = self.instance.get_customer(customer_id)

        slot = self.get_time_slot(arrival_time)

        probability = self.get_presence_probability(
            customer_id,
            arrival_time
        )

        if forced_presence is None:

            present = self.rng.random() < probability

        else:

            if not isinstance(forced_presence, bool):
                raise ValueError("Invalid forced presence")

            present = forced_presence

        service_duration = 0.0
        load_change = 0.0

        if present:

            service_duration = customer.service_time

            if customer.is_delivery():

                load_change = -customer.weight

            elif customer.is_pickup():

                load_change = customer.weight

        load_after = current_load + load_change

        if load_after < -1e-9:
            raise ValueError("Delivery parcel missing")

        capacity_feasible = (
            load_after <= capacity + 1e-9
        )

        event = ServiceEvent(
            customer_id=customer_id,
            arrival_time=arrival_time,
            time_slot=slot,
            presence_probability=probability,
            present=present,
            service_duration=service_duration,
            departure_time=arrival_time + service_duration,
            load_before=current_load,
            load_after=load_after,
            load_change=load_change,
            capacity_feasible=capacity_feasible,
            requires_replanning=(
                not present or not capacity_feasible
            )
        )

        # Do not commit physically infeasible service.

        if not capacity_feasible:
            return event

        self.events.append(event)

        self.attempted_customers.add(customer_id)

        if present:

            self.successful_customers.add(customer_id)

        else:

            self.failed_customers.add(customer_id)

        return event

    def get_pending_customers(self):

        all_customers = {
            customer.customer_id
            for customer in self.instance.customers
        }

        return sorted(
            all_customers - self.attempted_customers
        )

    def summary(self):

        attempted = len(self.attempted_customers)
        successful = len(self.successful_customers)
        failed = len(self.failed_customers)

        return {
            "attempted": attempted,
            "successful": successful,
            "failed": failed,
            "pending": len(self.get_pending_customers()),
            "successful_customers": sorted(
                self.successful_customers
            ),
            "failed_customers": sorted(
                self.failed_customers
            ),
            "pending_customers": self.get_pending_customers(),
            "failure_rate": (
                failed / attempted if attempted else 0.0
            ),
            "total_service_time": sum(
                event.service_duration
                for event in self.events
            )
        }


if __name__ == "__main__":

    from pathlib import Path
    from copy import deepcopy
    from dataclasses import replace

    from config import Config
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

    execution = OnlineExecution(
        instance,
        config,
        seed=0
    )

    delivery = next(
        c for c in instance.customers
        if c.is_delivery()
    )

    pickup = next(
        c for c in instance.customers
        if c.is_pickup()
    )

    # TEST 1

    print("\n--- Time Slot Test ---")

    for arrival, expected in [
        (0.0, 0),
        (59.99, 0),
        (60.0, 1),
        (120.0, 2),
        (420.0, 7),
        (480.0, 7)
    ]:

        assert execution.get_time_slot(arrival) == expected

    print("Time slot test passed!")

    # TEST 2

    print("\n--- Successful Delivery Test ---")

    event = execution.execute_service(
        delivery.customer_id,
        arrival_time=90.0,
        current_load=20.0,
        capacity=100.0,
        forced_presence=True
    )

    assert event.present is True

    assert abs(
        event.load_after - (20.0 - delivery.weight)
    ) < 1e-9

    assert event.service_duration == delivery.service_time

    assert event.requires_replanning is False

    print(event)

    print("Successful delivery passed!")

    # TEST 3

    print("\n--- Failed Delivery Test ---")

    execution.reset()

    event = execution.execute_service(
        delivery.customer_id,
        arrival_time=90.0,
        current_load=20.0,
        capacity=100.0,
        forced_presence=False
    )

    assert event.present is False
    assert event.load_after == 20.0
    assert event.service_duration == 0.0
    assert event.departure_time == 90.0
    assert event.requires_replanning is True

    print(event)

    print("Failed delivery passed!")

    # TEST 4

    print("\n--- Successful Pickup Test ---")

    execution.reset()

    event = execution.execute_service(
        pickup.customer_id,
        arrival_time=90.0,
        current_load=20.0,
        capacity=100.0,
        forced_presence=True
    )

    assert abs(
        event.load_after - (20.0 + pickup.weight)
    ) < 1e-9

    assert event.service_duration == pickup.service_time

    print("Successful pickup passed!")

    # TEST 5

    print("\n--- Failed Pickup Test ---")

    execution.reset()

    event = execution.execute_service(
        pickup.customer_id,
        arrival_time=90.0,
        current_load=20.0,
        capacity=100.0,
        forced_presence=False
    )

    assert event.load_after == 20.0
    assert event.service_duration == 0.0
    assert event.requires_replanning is True

    print("Failed pickup passed!")

    # TEST 6

    print("\n--- Capacity Violation Test ---")

    execution.reset()

    event = execution.execute_service(
        pickup.customer_id,
        arrival_time=90.0,
        current_load=100.0,
        capacity=100.0,
        forced_presence=True
    )

    assert event.capacity_feasible is False
    assert event.requires_replanning is True

    assert pickup.customer_id not in (
        execution.attempted_customers
    )

    print("Capacity violation detected!")

    # TEST 7

    print("\n--- Deterministic Presence Test ---")

    execution.reset()

    event = execution.execute_service(
        delivery.customer_id,
        arrival_time=90.0,
        current_load=20.0,
        capacity=100.0
    )

    assert event.presence_probability == 1.0
    assert event.present is True

    print("Deterministic presence passed!")

    # TEST 8

    print("\n--- Stochastic Probability Test ---")

    stochastic_config = deepcopy(config)

    stochastic_config.data["deterministic"] = False

    stochastic_instance = replace(
        instance,
        customers=tuple(
            replace(
                customer,
                home_probabilities=(
                    0.8, 0.7, 0.6, 0.5,
                    0.4, 0.5, 0.7, 0.9
                )
            )
            if customer.customer_id == delivery.customer_id
            else customer
            for customer in instance.customers
        )
    )

    stochastic_execution = OnlineExecution(
        stochastic_instance,
        stochastic_config,
        seed=0
    )

    probability = (
        stochastic_execution.get_presence_probability(
            delivery.customer_id,
            90.0
        )
    )

    assert abs(probability - 0.7) < 1e-9

    print("Stochastic probability passed!")

    # TEST 9

    print("\n--- Reproducibility Test ---")

    first = stochastic_execution.execute_service(
        delivery.customer_id,
        90.0,
        20.0,
        100.0
    )

    stochastic_execution.reset()

    second = stochastic_execution.execute_service(
        delivery.customer_id,
        90.0,
        20.0,
        100.0
    )

    assert first == second

    print("Reproducibility passed!")

    # TEST 10

    print("\n--- Duplicate Attempt Test ---")

    try:

        stochastic_execution.execute_service(
            delivery.customer_id,
            90.0,
            20.0,
            100.0
        )

    except ValueError:

        print("Duplicate attempt correctly rejected!")

    else:

        raise AssertionError(
            "Duplicate attempt was accepted"
        )

    # TEST 11

    print("\n--- Integrated Service Test ---")

    execution.reset()

    execution.execute_service(
        delivery.customer_id,
        90.0,
        20.0,
        100.0,
        forced_presence=True
    )

    execution.execute_service(
        pickup.customer_id,
        120.0,
        20.0 - delivery.weight,
        100.0,
        forced_presence=False
    )

    summary = execution.summary()

    assert summary["attempted"] == 2
    assert summary["successful"] == 1
    assert summary["failed"] == 1
    assert summary["failure_rate"] == 0.5

    assert summary["pending"] == (
        instance.customer_count - 2
    )

    print(summary)

    print("Integrated service test passed!")

    # TEST 12

    print("\n--- Reset Test ---")

    execution.reset()

    assert execution.summary()["attempted"] == 0
    assert len(execution.events) == 0

    print("Reset test passed!")

    print("\nALL ONLINE SERVICE TESTS PASSED!")