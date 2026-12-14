from copy import deepcopy


class ResidualRouteManager:

    def __init__(self, solution):

        self.original_solution = deepcopy(solution)
        self.solution = deepcopy(solution)

        self.reset()

    def reset(self):

        self.solution = deepcopy(self.original_solution)

        self.truck_positions = {
            pair.pair_id: 0
            for pair in self.solution.vehicle_pairs
        }

        self.attempted_customers = set()
        self.successful_customers = set()
        self.failed_customers = set()

        self.completed_sorties = set()
        self.active_sorties = {}

        self.drone_positions = {}

        self.deferred_by_pair = {
            pair.pair_id: set()
            for pair in self.solution.vehicle_pairs
        }

    def get_pair(self, pair_id):

        for pair in self.solution.vehicle_pairs:

            if pair.pair_id == pair_id:
                return pair

        raise ValueError("Vehicle pair not found")

    def get_sortie(self, pair_id, sortie_index):

        pair = self.get_pair(pair_id)

        for sortie in pair.sorties:

            if sortie.sortie_index == sortie_index:
                return sortie

        raise ValueError("Sortie not found")

    def get_frozen_truck_route(self, pair_id):

        pair = self.get_pair(pair_id)

        position = self.truck_positions[pair_id]

        return list(
            pair.truck_route[:position + 1]
        )

    def get_residual_truck_route(self, pair_id):

        pair = self.get_pair(pair_id)

        position = self.truck_positions[pair_id]

        return list(
            pair.truck_route[position:]
        )

    def get_current_truck_node(self, pair_id):

        pair = self.get_pair(pair_id)

        position = self.truck_positions[pair_id]

        return pair.truck_route[position]

    def truncate_active_sortie(
            self,
            pair_id,
            kept_customers
    ):

        sortie = self.get_active_sortie(pair_id)

        if sortie is None:
            raise ValueError("No active sortie")

        key = (pair_id, sortie.sortie_index)

        position = self.drone_positions[key]

        visited = sortie.customers[:position]
        remaining = sortie.customers[position:]

        kept_customers = list(kept_customers)

        if kept_customers != remaining[:len(kept_customers)]:
            raise ValueError(
                "Truncation must preserve route order"
            )

        if not set(visited).issubset(
                self.attempted_customers
        ):
            raise ValueError(
                "Visited customer service is incomplete"
            )

        removed = remaining[len(kept_customers):]

        sortie.customers = visited + kept_customers

        self.deferred_by_pair[pair_id].update(removed)

        return removed

    def advance_truck(self, pair_id, node):

        pair = self.get_pair(pair_id)

        position = self.truck_positions[pair_id]

        next_position = position + 1

        if next_position >= len(pair.truck_route):

            raise ValueError("Truck route completed")

        expected_node = pair.truck_route[next_position]

        if node != expected_node:

            raise ValueError("Invalid truck movement")

        # Truck cannot leave an unresolved recovery node.

        if pair_id in self.active_sorties:

            active = self.active_sorties[pair_id]

            sortie = self.get_sortie(pair_id, active)

            if (
                self.get_current_truck_node(pair_id)
                == sortie.recovery_node
            ):

                raise ValueError(
                    "Active drone must be recovered"
                )

        self.truck_positions[pair_id] = next_position

    def record_attempt(
        self,
        customer_id,
        successful
    ):

        if customer_id == 0:

            raise ValueError("Depot is not a customer")

        if not isinstance(successful, bool):

            raise ValueError("Invalid service outcome")

        if customer_id in self.attempted_customers:

            raise ValueError("Customer already attempted")

        if customer_id not in self.get_all_customers():

            raise ValueError("Unknown customer")

        self.attempted_customers.add(customer_id)

        if successful:

            self.successful_customers.add(customer_id)

        else:

            self.failed_customers.add(customer_id)

    def get_all_customers(self):

        customers = set(
            self.solution.unserved_customers
        )

        for pair in self.solution.vehicle_pairs:
            customers.update(
                pair.get_truck_customers()
            )

            customers.update(
                pair.get_drone_customers()
            )

            customers.update(
                self.deferred_by_pair[pair.pair_id]
            )

        return customers

    def start_sortie(self, pair_id, sortie_index):

        if pair_id in self.active_sorties:

            raise ValueError("Drone already active")

        key = (pair_id, sortie_index)

        if key in self.completed_sorties:

            raise ValueError("Sortie already completed")

        sortie = self.get_sortie(
            pair_id,
            sortie_index
        )

        if (
            self.get_current_truck_node(pair_id)
            != sortie.launch_node
        ):

            raise ValueError("Incorrect launch node")

        if sortie.launch_node == 0:

            raise ValueError("Depot launch prohibited")

        if sortie.recovery_node == 0:

            raise ValueError("Depot recovery prohibited")

        if any(
            customer in self.attempted_customers
            for customer in sortie.customers
        ):

            raise ValueError(
                "Sortie contains attempted customer"
            )

        self.active_sorties[pair_id] = sortie_index

        self.drone_positions[key] = 0

    def get_active_sortie(self, pair_id):

        if pair_id not in self.active_sorties:

            return None

        return self.get_sortie(
            pair_id,
            self.active_sorties[pair_id]
        )

    def advance_drone(self, pair_id, node):

        sortie = self.get_active_sortie(pair_id)

        if sortie is None:

            raise ValueError("No active sortie")

        key = (pair_id, sortie.sortie_index)

        route = sortie.get_route()

        position = self.drone_positions[key]

        next_position = position + 1

        if next_position >= len(route):

            raise ValueError("Drone route completed")

        if node != route[next_position]:

            raise ValueError("Invalid drone movement")

        self.drone_positions[key] = next_position

    def get_frozen_drone_route(self, pair_id):

        sortie = self.get_active_sortie(pair_id)

        if sortie is None:

            return []

        key = (pair_id, sortie.sortie_index)

        position = self.drone_positions[key]

        return list(
            sortie.get_route()[:position + 1]
        )

    def get_residual_drone_route(self, pair_id):

        sortie = self.get_active_sortie(pair_id)

        if sortie is None:

            return []

        key = (pair_id, sortie.sortie_index)

        position = self.drone_positions[key]

        return list(
            sortie.get_route()[position:]
        )

    def complete_sortie(self, pair_id):

        sortie = self.get_active_sortie(pair_id)

        if sortie is None:

            raise ValueError("No active sortie")

        key = (pair_id, sortie.sortie_index)

        route = sortie.get_route()

        if self.drone_positions[key] != len(route) - 1:

            raise ValueError("Drone has not returned")

        if (
            self.get_current_truck_node(pair_id)
            != sortie.recovery_node
        ):

            raise ValueError("Truck not at recovery node")

        if not set(sortie.customers).issubset(
            self.attempted_customers
        ):

            raise ValueError(
                "Unresolved customer in completed sortie"
            )

        self.completed_sorties.add(key)

        del self.active_sorties[pair_id]

    def get_pending_customers(self, pair_id=None):

        if pair_id is None:

            customers = self.get_all_customers()

        else:

            pair = self.get_pair(pair_id)

            customers = set(
                pair.get_truck_customers()
            )

            customers.update(
                pair.get_drone_customers()
            )

            customers.update(self.deferred_by_pair[pair_id])

        return sorted(
            customers - self.attempted_customers
        )

    def get_protected_customers(self, pair_id):

        protected = set(
            self.get_frozen_truck_route(pair_id)
        )

        protected.update(self.attempted_customers)

        active = self.get_active_sortie(pair_id)

        if active is not None:

            protected.add(active.launch_node)
            protected.add(active.recovery_node)

            # Active sortie is locked for ordinary ALNS.
            # Special truncation will be handled separately.

            protected.update(active.customers)

        pair = self.get_pair(pair_id)

        for sortie in pair.sorties:

            key = (pair_id, sortie.sortie_index)

            if key in self.completed_sorties:

                protected.add(sortie.launch_node)
                protected.add(sortie.recovery_node)
                protected.update(sortie.customers)

        protected.discard(0)

        return sorted(protected)

    def get_replannable_customers(self, pair_id):

        pending = set(
            self.get_pending_customers(pair_id)
        )

        protected = set(
            self.get_protected_customers(pair_id)
        )

        return sorted(pending - protected)

    def summary(self, pair_id):

        return {
            "pair_id": pair_id,
            "current_truck_node":
                self.get_current_truck_node(pair_id),
            "frozen_truck_route":
                self.get_frozen_truck_route(pair_id),
            "residual_truck_route":
                self.get_residual_truck_route(pair_id),
            "active_sortie":
                self.active_sorties.get(pair_id),
            "frozen_drone_route":
                self.get_frozen_drone_route(pair_id),
            "residual_drone_route":
                self.get_residual_drone_route(pair_id),
            "pending_customers":
                self.get_pending_customers(pair_id),
            "protected_customers":
                self.get_protected_customers(pair_id),
            "replannable_customers":
                self.get_replannable_customers(pair_id)
        }


if __name__ == "__main__":

    from models import Solution, VehiclePair, Sortie

    def expect_error(function):

        try:
            function()
        except ValueError:
            return

        raise AssertionError("Expected ValueError")

    solution = Solution(
        vehicle_pairs=[
            VehiclePair(
                pair_id=1,
                truck_route=[0, 1, 2, 3, 4, 0],
                sorties=[
                    Sortie(
                        sortie_index=1,
                        launch_node=2,
                        recovery_node=3,
                        customers=[5, 6]
                    )
                ]
            )
        ],
        unserved_customers=[]
    )

    manager = ResidualRouteManager(solution)

    # TEST 1

    print("\n--- Initialization Test ---")

    assert manager.get_current_truck_node(1) == 0

    assert manager.get_frozen_truck_route(1) == [0]

    assert manager.get_pending_customers() == [
        1, 2, 3, 4, 5, 6
    ]

    print("Initialization passed!")

    # TEST 2

    print("\n--- Truck Progress Test ---")

    manager.advance_truck(1, 1)

    manager.record_attempt(1, True)

    assert manager.get_current_truck_node(1) == 1

    assert manager.get_frozen_truck_route(1) == [0, 1]

    print("Truck progress passed!")

    # TEST 3

    print("\n--- Residual Truck Route Test ---")

    assert manager.get_residual_truck_route(1) == [
        1, 2, 3, 4, 0
    ]

    print("Residual truck route passed!")

    # TEST 4

    print("\n--- Failed Customer Test ---")

    manager.advance_truck(1, 2)

    manager.record_attempt(2, False)

    assert 2 in manager.failed_customers

    assert 2 not in manager.get_pending_customers()

    print("Failed customer correctly excluded!")

    # TEST 5

    print("\n--- Duplicate Attempt Test ---")

    expect_error(
        lambda: manager.record_attempt(2, True)
    )

    print("Duplicate attempt rejected!")

    # TEST 6

    print("\n--- Invalid Truck Movement Test ---")

    expect_error(
        lambda: manager.advance_truck(1, 4)
    )

    assert manager.get_current_truck_node(1) == 2

    print("Invalid truck movement rejected!")

    # TEST 7

    print("\n--- Sortie Launch Test ---")

    manager.start_sortie(1, 1)

    assert manager.active_sorties[1] == 1

    assert manager.get_frozen_drone_route(1) == [2]

    assert manager.get_residual_drone_route(1) == [
        2, 5, 6, 3
    ]

    print("Sortie launch passed!")

    # TEST 8

    print("\n--- Active Sortie Protection Test ---")

    assert manager.get_protected_customers(1) == [
        1, 2, 3, 5, 6
    ]

    assert manager.get_replannable_customers(1) == [4]

    print("Active sortie protection passed!")

    # TEST 9

    print("\n--- Drone Progress Test ---")

    manager.advance_drone(1, 5)

    manager.record_attempt(5, True)

    assert manager.get_frozen_drone_route(1) == [
        2, 5
    ]

    assert manager.get_residual_drone_route(1) == [
        5, 6, 3
    ]

    print("Drone progress passed!")

    # TEST 10

    print("\n--- Drone Failure Test ---")

    manager.advance_drone(1, 6)

    manager.record_attempt(6, False)

    assert manager.failed_customers == {2, 6}

    assert manager.get_pending_customers() == [3, 4]

    print("Drone failure passed!")

    # TEST 11

    print("\n--- Premature Recovery Test ---")

    expect_error(
        lambda: manager.complete_sortie(1)
    )

    print("Premature recovery rejected!")

    # TEST 12

    print("\n--- Recovery Protection Test ---")

    manager.advance_truck(1, 3)

    expect_error(
        lambda: manager.advance_truck(1, 4)
    )

    print("Recovery protection passed!")

    # TEST 13

    print("\n--- Sortie Completion Test ---")

    manager.advance_drone(1, 3)

    manager.complete_sortie(1)

    assert manager.get_active_sortie(1) is None

    assert (1, 1) in manager.completed_sorties

    manager.record_attempt(3, True)

    assert manager.get_replannable_customers(1) == [4]

    print("Sortie completion passed!")

    # TEST 14

    print("\n--- Completed Route Test ---")

    manager.advance_truck(1, 4)

    manager.record_attempt(4, True)

    manager.advance_truck(1, 0)

    assert manager.get_pending_customers() == []

    assert manager.get_replannable_customers(1) == []

    assert manager.get_residual_truck_route(1) == [0]

    assert manager.successful_customers == {
        1, 3, 4, 5
    }

    print(manager.summary(1))

    print("Completed route passed!")

    # TEST 15

    print("\n--- Original Solution Protection Test ---")

    assert solution.vehicle_pairs[0].truck_route == [
        0, 1, 2, 3, 4, 0
    ]

    assert solution.vehicle_pairs[0].sorties[0].customers == [
        5, 6
    ]

    print("Original solution protected!")

    # TEST 16

    print("\n--- Reset Test ---")

    manager.reset()

    assert manager.attempted_customers == set()

    assert manager.active_sorties == {}

    assert manager.completed_sorties == set()

    assert manager.get_current_truck_node(1) == 0

    assert len(manager.get_pending_customers()) == 6

    print("Reset passed!")

    print("\nALL RESIDUAL ROUTE TESTS PASSED!")
