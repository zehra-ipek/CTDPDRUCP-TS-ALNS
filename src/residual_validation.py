from collections import Counter
from copy import deepcopy


class ResidualRouteValidator:

    def __init__(
        self,
        manager,
        pair_id,
        committed_next_node=None
    ):

        self.manager = manager
        self.pair_id = pair_id

        self.baseline = deepcopy(
            manager.solution
        )

        self.frozen_route = (
            manager.get_frozen_truck_route(pair_id)
        )

        self.attempted = set(
            manager.attempted_customers
        )

        self.deferred = set(
            manager.deferred_by_pair[pair_id]
        )

        self.committed_next_node = (
            committed_next_node
        )

        self.locked_sorties = {
            index
            for pid, index in manager.completed_sorties
            if pid == pair_id
        }

        active = manager.get_active_sortie(pair_id)

        if active is not None:

            self.locked_sorties.add(
                active.sortie_index
            )

    def sortie_signature(self, sortie):

        return (
            sortie.sortie_index,
            sortie.launch_node,
            tuple(sortie.customers),
            sortie.recovery_node
        )

    def pair_signature(self, pair):

        return (
            tuple(pair.truck_route),
            tuple(sorted(
                self.sortie_signature(s)
                for s in pair.sorties
            ))
        )

    def customer_counter(self, pair):

        customers = [
            node
            for node in pair.truck_route
            if node != 0
        ]

        for sortie in pair.sorties:

            customers.extend(
                sortie.customers
            )

        return Counter(customers)

    def validate(self, candidate):

        violations = []

        original_pairs = {
            p.pair_id: p
            for p in self.baseline.vehicle_pairs
        }

        candidate_pairs = {
            p.pair_id: p
            for p in candidate.vehicle_pairs
        }

        if (
            set(original_pairs)
            != set(candidate_pairs)
            or len(candidate_pairs)
            != len(candidate.vehicle_pairs)
        ):

            return {
                "feasible": False,
                "violations": [
                    "Vehicle pair set changed"
                ]
            }

        # Other clusters must remain unchanged.

        for pid in original_pairs:

            if pid == self.pair_id:
                continue

            if (
                self.pair_signature(original_pairs[pid])
                != self.pair_signature(candidate_pairs[pid])
            ):

                violations.append(
                    "Cross-cluster modification"
                )

        original = original_pairs[self.pair_id]
        pair = candidate_pairs[self.pair_id]

        route = pair.truck_route

        frozen_length = len(self.frozen_route)

        # Executed truck route.

        if route[:frozen_length] != self.frozen_route:

            violations.append(
                "Frozen truck route changed"
            )

        # Already dispatched truck movement.

        if self.committed_next_node is not None:

            if (
                len(route) <= frozen_length
                or route[frozen_length]
                != self.committed_next_node
            ):

                violations.append(
                    "Committed truck movement changed"
                )

        # Depot structure.

        if (
            len(route) < 2
            or route[0] != 0
            or route[-1] != 0
            or 0 in route[1:-1]
        ):

            violations.append(
                "Invalid depot structure"
            )

        # Preserve customer coverage.

        expected = self.customer_counter(original)

        for customer_id in self.deferred:

            if customer_id not in self.attempted:

                expected[customer_id] = 1

        actual = self.customer_counter(pair)

        if actual != expected:

            violations.append(
                "Customer coverage changed"
            )

        if any(
            amount != 1
            for amount in actual.values()
        ):

            violations.append(
                "Duplicate customer"
            )

        if Counter(candidate.unserved_customers) != Counter(
            self.baseline.unserved_customers
        ):

            violations.append(
                "Unserved customer list changed"
            )

        # Preserve active and completed sorties.

        original_sorties = {
            s.sortie_index: s
            for s in original.sorties
        }

        candidate_sorties = {
            s.sortie_index: s
            for s in pair.sorties
        }

        if len(candidate_sorties) != len(pair.sorties):

            violations.append(
                "Duplicate sortie index"
            )

        for index in self.locked_sorties:

            if index not in candidate_sorties:

                violations.append(
                    "Locked sortie removed"
                )

                continue

            if (
                self.sortie_signature(
                    original_sorties[index]
                )
                != self.sortie_signature(
                    candidate_sorties[index]
                )
            ):

                violations.append(
                    "Locked sortie modified"
                )

        # Validate sortie endpoints and ordering.

        intervals = []

        for sortie in pair.sorties:

            if (
                sortie.launch_node == 0
                or sortie.recovery_node == 0
                or sortie.launch_node not in route
                or sortie.recovery_node not in route
            ):

                violations.append(
                    "Invalid sortie endpoints"
                )

                continue

            launch = route.index(
                sortie.launch_node
            )

            recovery = route.index(
                sortie.recovery_node
            )

            if launch >= recovery:

                violations.append(
                    "Invalid sortie order"
                )

            if sortie.sortie_index not in self.locked_sorties:

                if launch < frozen_length - 1:

                    violations.append(
                        "Launch in executed route"
                    )

                if set(sortie.customers) & self.attempted:

                    violations.append(
                        "Attempted customer reassigned"
                    )

                if not sortie.customers:

                    violations.append(
                        "Empty future sortie"
                    )

            intervals.append(
                (launch, recovery)
            )

        intervals.sort()

        for i in range(len(intervals) - 1):

            if intervals[i][1] > intervals[i + 1][0]:

                violations.append(
                    "Overlapping sorties"
                )

        return {
            "feasible": not violations,
            "violations": violations
        }

    def is_valid(self, candidate):

        return self.validate(candidate)["feasible"]


if __name__ == "__main__":

    from models import Solution, VehiclePair, Sortie
    from residual_route import ResidualRouteManager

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
            ),
            VehiclePair(
                pair_id=2,
                truck_route=[0, 7, 8, 0],
                sorties=[]
            )
        ],
        unserved_customers=[]
    )

    manager = ResidualRouteManager(solution)

    manager.advance_truck(1, 1)
    manager.record_attempt(1, False)

    manager.advance_truck(1, 2)
    manager.record_attempt(2, True)

    manager.start_sortie(1, 1)

    validator = ResidualRouteValidator(
        manager,
        pair_id=1
    )

    def candidate():

        return deepcopy(manager.solution)

    print("\n--- Original Route Test ---")

    assert validator.is_valid(candidate())

    print("Original route accepted!")


    print("\n--- Frozen Route Test ---")

    c = candidate()

    c.vehicle_pairs[0].truck_route = [
        0, 2, 1, 3, 4, 0
    ]

    assert not validator.is_valid(c)

    print("Frozen route protected!")


    print("\n--- Active Sortie Test ---")

    c = candidate()

    c.vehicle_pairs[0].sorties[0].customers = [
        6, 5
    ]

    assert not validator.is_valid(c)

    print("Active sortie protected!")


    print("\n--- Local Modification Test ---")

    c = candidate()

    c.vehicle_pairs[0].truck_route = [
        0, 1, 2, 4, 3, 0
    ]

    assert validator.is_valid(c)

    print("Local modification accepted!")


    print("\n--- Cross Cluster Test ---")

    c = candidate()

    c.vehicle_pairs[1].truck_route = [
        0, 8, 7, 0
    ]

    assert not validator.is_valid(c)

    print("Cross cluster rejected!")


    print("\n--- Missing Customer Test ---")

    c = candidate()

    c.vehicle_pairs[0].truck_route.remove(4)

    assert not validator.is_valid(c)

    print("Missing customer rejected!")


    print("\n--- Duplicate Customer Test ---")

    c = candidate()

    c.vehicle_pairs[0].truck_route.insert(4, 1)

    assert not validator.is_valid(c)

    print("Duplicate customer rejected!")


    print("\n--- Recovery Node Protection Test ---")

    c = candidate()

    c.vehicle_pairs[0].sorties[0].recovery_node = 4

    assert not validator.is_valid(c)

    print("Recovery node protected!")


    print("\n--- Committed Movement Test ---")

    committed_validator = ResidualRouteValidator(
        manager,
        pair_id=1,
        committed_next_node=3
    )

    c = candidate()

    c.vehicle_pairs[0].truck_route = [
        0, 1, 2, 4, 3, 0
    ]

    assert not committed_validator.is_valid(c)

    print("Committed movement protected!")


    print("\n--- Deferred Customer Test ---")

    manager.advance_drone(1, 5)
    manager.record_attempt(5, True)

    manager.truncate_active_sortie(
        1,
        []
    )

    validator = ResidualRouteValidator(
        manager,
        pair_id=1
    )

    c = candidate()

    assert not validator.is_valid(c)

    c.vehicle_pairs[0].truck_route.insert(
        -1,
        6
    )

    assert validator.is_valid(c)

    print("Deferred customer restored!")


    print("\nALL RESIDUAL VALIDATION TESTS PASSED!")