from models import Instance, Customer, Drone, Sortie, Solution


class EligibilityValidator:

    def __init__(self, instance: Instance):

        self.instance = instance

    def check_customer(
            self,
            customer: Customer,
            drone: Drone
    ):

        violations = []

        # 1. Explicit drone restriction

        if not customer.drone_eligible:
            violations.append({
                "reason": "Customer is restricted to truck service",
                "customer_id": customer.customer_id
            })

        # 2. Weight restriction

        if customer.weight > drone.capacity + 1e-9:
            violations.append({
                "reason": "Customer weight exceeds drone capacity",
                "customer_id": customer.customer_id,
                "weight": customer.weight,
                "capacity": drone.capacity
            })

        return {
            "customer_id": customer.customer_id,
            "eligible": len(violations) == 0,
            "weight": customer.weight,
            "violations": violations
        }

        violations = []

        if customer.weight > drone.capacity + 1e-9:

            violations.append({
                "reason": "Customer weight exceeds drone capacity",
                "customer_id": customer.customer_id,
                "weight": customer.weight,
                "capacity": drone.capacity
            })

        return {
            "customer_id": customer.customer_id,
            "eligible": len(violations) == 0,
            "weight": customer.weight,
            "violations": violations
        }
    def classify_customers(self, drone: Drone):

        eligible_customers = []

        truck_only_customers = []

        for customer in self.instance.customers:

            result = self.check_customer(
                customer,
                drone
            )

            if result["eligible"]:

                eligible_customers.append(
                    customer.customer_id
                )

            else:

                truck_only_customers.append(
                    customer.customer_id
                )

        return {
            "eligible_customers": eligible_customers,
            "truck_only_customers": truck_only_customers
        }
    def check_sortie_eligibility(
        self,
        sortie: Sortie,
        drone: Drone
    ):

        violations = []

        ineligible_customers = []

        for customer_id in sortie.customers:

            customer = self.instance.get_customer(
                customer_id
            )

            result = self.check_customer(
                customer,
                drone
            )

            if not result["eligible"]:

                ineligible_customers.append(
                    customer_id
                )

                violations.extend(
                    result["violations"]
                )

        return {
            "feasible": len(violations) == 0,
            "sortie_index": sortie.sortie_index,
            "customer_count": len(sortie.customers),
            "ineligible_customers": ineligible_customers,
            "violations": violations
        }
    def check_solution_eligibility(
        self,
        solution: Solution
    ):

        violations = []

        pair_results = []

        checked_sorties = 0

        # 1. Map drone IDs to drone objects

        drone_map = {
            drone.drone_id: drone
            for drone in self.instance.drones
        }

        # 2. Iterate over vehicle pairs

        for pair in solution.vehicle_pairs:

            drone = drone_map.get(pair.pair_id)

            if drone is None:

                violations.append({
                    "reason": "Drone not found",
                    "pair_id": pair.pair_id
                })

                continue

            sortie_results = []

            # 3. Check each sortie

            for sortie in pair.sorties:

                result = self.check_sortie_eligibility(
                    sortie,
                    drone
                )

                checked_sorties += 1

                sortie_results.append(result)

                for violation in result["violations"]:

                    violations.append({
                        **violation,
                        "pair_id": pair.pair_id,
                        "sortie_index": sortie.sortie_index
                    })

            pair_results.append({
                "pair_id": pair.pair_id,
                "feasible": all(
                    result["feasible"]
                    for result in sortie_results
                ),
                "sortie_results": sortie_results
            })

        return {
            "feasible": len(violations) == 0,
            "checked_sorties": checked_sorties,
            "pair_results": pair_results,
            "violation_count": len(violations),
            "violations": violations
        }
if __name__ == "__main__":

    from pathlib import Path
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

    drone = instance.drones[0]

    validator = EligibilityValidator(instance)

    print("--- Drone Eligibility Test ---")

    print("Drone capacity:", drone.capacity)

    for customer in instance.customers:

        result = validator.check_customer(
            customer,
            drone
        )

        print(
            "Customer:", customer.customer_id,
            "| Weight:", customer.weight,
            "| Eligible:", result["eligible"]
        )

    result = validator.classify_customers(drone)

    print("\nEligible customers:",
          result["eligible_customers"])

    print("Truck-only customers:",
          result["truck_only_customers"])

    assert result["truck_only_customers"] == [
        6, 7, 11, 12, 14, 15
    ]

    assert len(result["eligible_customers"]) == 9

    print("\nAll eligibility tests passed!")
    from dataclasses import replace

    print("\n--- Extended Eligibility Tests ---")

    original_customer = instance.get_customer(1)

    test_cases = [

        ("Normal customer", 3.0, True, True),

        ("Overweight customer", 10.0, True, False),

        ("Restricted customer", 3.0, False, False),

        ("Both violations", 10.0, False, False),

        ("Exact capacity", 9.0, True, True),

        ("Above capacity", 9.01, True, False),

        ("Below capacity", 8.99, True, True)
    ]

    for name, weight, allowed, expected in test_cases:

        test_customer = replace(
            original_customer,
            weight=weight,
            drone_eligible=allowed
        )

        result = validator.check_customer(
            test_customer,
            drone
        )

        print("\nTest:", name)

        print("Weight:", weight)

        print("Drone allowed:", allowed)

        print("Eligible:", result["eligible"])

        print("Violations:", result["violations"])

        assert result["eligible"] == expected

    print("\nAll extended eligibility tests passed!")
    from data_loader import load_solution

    solution = load_solution(
        experiment / "solution_detail.json"
    )

    print("\n--- Sortie Eligibility Tests ---")

    for pair in solution.vehicle_pairs:

        for sortie in pair.sorties:

            result = validator.check_sortie_eligibility(
                sortie,
                drone
            )

            print("\nSortie:", sortie.sortie_index)

            print("Route:", sortie.get_route())

            print("Feasible:", result["feasible"])

            print(
                "Ineligible customers:",
                result["ineligible_customers"]
            )

            print("Violations:", result["violations"])

            expected = sortie.sortie_index == 1

            assert result["feasible"] == expected

    print("\nAll reference sortie eligibility tests passed!")
    from copy import deepcopy

    print("\n--- Negative Sortie Eligibility Tests ---")

    original_sortie = solution.vehicle_pairs[0].sorties[0]

    test_cases = [
        ("Eligible customer", [5], True),
        ("Restricted customer", [14], False),
        ("Overweight customer", [15], False),
        ("Mixed customers", [5, 15], False),
        ("Two eligible customers", [5, 3], True),
        ("Empty customer list", [], True)
    ]

    for name, customers, expected in test_cases:
        test_sortie = replace(
            original_sortie,
            customers=customers
        )

        result = validator.check_sortie_eligibility(
            test_sortie,
            drone
        )

        print("\nTest:", name)
        print("Customers:", customers)
        print("Feasible:", result["feasible"])
        print("Ineligible customers:",
              result["ineligible_customers"])
        print("Violations:", result["violations"])

        assert result["feasible"] == expected

    print("\nAll negative sortie eligibility tests passed!")

    # Original reference solution must now be rejected

    print("\n--- Original Reference Eligibility Test ---")

    result = validator.check_solution_eligibility(solution)

    print("Feasible:", result["feasible"])
    print("Checked sorties:", result["checked_sorties"])
    print("Violation count:", result["violation_count"])
    print("Violations:", result["violations"])

    assert result["feasible"] is False
    assert result["checked_sorties"] == 3
    assert result["violation_count"] == 2

    print("Original reference correctly rejected!")

    # Create a new eligibility-compatible test solution

    eligible_solution = deepcopy(solution)

    pair = eligible_solution.vehicle_pairs[0]

    for sortie in pair.sorties:

        if sortie.sortie_index in (0, 2):

            recovery_index = pair.truck_route.index(
                sortie.recovery_node
            )

            for customer_id in sortie.customers:
                pair.truck_route.insert(
                    recovery_index,
                    customer_id
                )

                recovery_index += 1

    pair.sorties = [
        sortie for sortie in pair.sorties
        if sortie.sortie_index == 1
    ]

    print("\n--- Integrated Eligibility Test ---")

    result = validator.check_solution_eligibility(
        eligible_solution
    )

    print("Feasible:", result["feasible"])
    print("Checked sorties:", result["checked_sorties"])
    print("Violation count:", result["violation_count"])
    print("Violations:", result["violations"])

    assert result["feasible"] is True
    assert result["checked_sorties"] == 1
    assert result["violation_count"] == 0

    print("\nIntegrated eligibility test passed!")

    print("\n--- Integrated Eligibility Negative Tests ---")

    # Test 1: Overweight customer

    test_solution = deepcopy(eligible_solution)

    test_solution.vehicle_pairs[0].sorties[0].customers = [15]

    result = validator.check_solution_eligibility(
        test_solution
    )

    print("\nOverweight Customer Test")
    print("Feasible:", result["feasible"])
    print("Violations:", result["violations"])

    assert result["feasible"] is False

    # Test 2: Unknown drone

    test_solution = deepcopy(eligible_solution)

    test_solution.vehicle_pairs[0].pair_id = 999

    result = validator.check_solution_eligibility(
        test_solution
    )

    print("\nUnknown Drone Test")
    print("Feasible:", result["feasible"])
    print("Violations:", result["violations"])

    assert result["feasible"] is False

    # Test 3: No sorties

    test_solution = deepcopy(eligible_solution)

    test_solution.vehicle_pairs[0].sorties = []

    result = validator.check_solution_eligibility(
        test_solution
    )

    print("\nNo Sorties Test")
    print("Feasible:", result["feasible"])

    assert result["feasible"] is True

    # Test 4: Restricted customer

    restricted_customers = tuple(
        replace(customer, drone_eligible=False)
        if customer.customer_id == 5
        else customer
        for customer in instance.customers
    )

    restricted_instance = replace(
        instance,
        customers=restricted_customers
    )

    restricted_validator = EligibilityValidator(
        restricted_instance
    )

    result = restricted_validator.check_solution_eligibility(
        eligible_solution
    )

    print("\nRestricted Customer Test")
    print("Feasible:", result["feasible"])
    print("Violations:", result["violations"])

    assert result["feasible"] is False

    # Test 5: Valid solution remains unchanged

    result = validator.check_solution_eligibility(
        eligible_solution
    )

    assert result["feasible"] is True

    print("\nAll integrated eligibility tests passed!")

    print("\nALL ELIGIBILITY TESTS PASSED!")