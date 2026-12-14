
import random


class TabuMemory:

    def __init__(self, tenure_min=3, tenure_max=6, seed=0):

        if tenure_min < 1 or tenure_max < tenure_min:
            raise ValueError("Invalid tabu tenure bounds")

        self.tenure_min = tenure_min
        self.tenure_max = tenure_max

        self.rng = random.Random(seed)
        self.memory = {}

        self.statistics = {
            "added": 0,
            "expired": 0,
            "tabu_rejections": 0,
            "aspiration_acceptances": 0
        }

    def calculate_tenure(self):

        return self.rng.randint(
            self.tenure_min,
            self.tenure_max
        )

    def add_move(
        self,
        customer_id,
        previous_assignment,
        iteration,
        tenure=None
    ):

        if tenure is None:
            tenure = self.calculate_tenure()

        if tenure < 1:
            raise ValueError("Tenure must be positive")

        key = (
            customer_id,
            previous_assignment
        )

        expiration = iteration + tenure

        self.memory[key] = max(
            self.memory.get(key, expiration),
            expiration
        )

        self.statistics["added"] += 1

        return self.memory[key]

    def is_tabu(
        self,
        customer_id,
        target_assignment,
        iteration
    ):

        key = (
            customer_id,
            target_assignment
        )

        expiration = self.memory.get(key)

        if expiration is None:
            return False

        return iteration < expiration

    def remove_expired(self, iteration):

        expired_keys = [
            key
            for key, expiration in self.memory.items()
            if expiration <= iteration
        ]

        for key in expired_keys:
            del self.memory[key]

        self.statistics["expired"] += len(
            expired_keys
        )

        return len(expired_keys)

    def check_aspiration(
        self,
        candidate_cost,
        global_best_cost,
        hard_feasible
    ):

        return (
            hard_feasible
            and candidate_cost < global_best_cost - 1e-9
        )

    def is_admissible(
        self,
        customer_id,
        target_assignment,
        iteration,
        candidate_cost,
        global_best_cost,
        hard_feasible
    ):

        if not hard_feasible:
            return False

        tabu = self.is_tabu(
            customer_id,
            target_assignment,
            iteration
        )

        if not tabu:
            return True

        aspiration = self.check_aspiration(
            candidate_cost,
            global_best_cost,
            hard_feasible
        )

        if aspiration:

            self.statistics[
                "aspiration_acceptances"
            ] += 1

            return True

        self.statistics["tabu_rejections"] += 1

        return False

    def clear(self):

        self.memory.clear()

    def summary(self):

        return {
            "active_entries": len(self.memory),
            "tenure_min": self.tenure_min,
            "tenure_max": self.tenure_max,
            **self.statistics
        }


# ==========================================
# TESTS
# ==========================================

if __name__ == "__main__":

    tabu = TabuMemory(
        tenure_min=3,
        tenure_max=6,
        seed=0
    )

    truck = (1, "truck")
    drone = (1, "drone")

    print("\n--- Tenure Test ---")

    for _ in range(100):

        tenure = tabu.calculate_tenure()

        assert 3 <= tenure <= 6

    print("Tenure test passed!")

    print("\n--- Reverse Move Test ---")

    expiration = tabu.add_move(
        customer_id=7,
        previous_assignment=truck,
        iteration=10,
        tenure=4
    )

    assert expiration == 14

    assert tabu.is_tabu(7, truck, 11)

    assert not tabu.is_tabu(7, drone, 11)

    print("Reverse move test passed!")

    print("\n--- Expiration Boundary Test ---")

    assert tabu.is_tabu(7, truck, 13)

    assert not tabu.is_tabu(7, truck, 14)

    print("Expiration boundary passed!")

    print("\n--- Independent Customer Test ---")

    assert not tabu.is_tabu(8, truck, 11)

    print("Independent customer passed!")

    print("\n--- Independent Vehicle Test ---")

    assert not tabu.is_tabu(
        7, (2, "truck"), 11
    )

    print("Independent vehicle passed!")

    print("\n--- Tabu Rejection Test ---")

    assert not tabu.is_admissible(
        7, truck, 11,
        candidate_cost=35,
        global_best_cost=30,
        hard_feasible=True
    )

    print("Tabu rejection passed!")

    print("\n--- Aspiration Test ---")

    assert tabu.is_admissible(
        7, truck, 11,
        candidate_cost=28,
        global_best_cost=30,
        hard_feasible=True
    )

    print("Aspiration passed!")

    print("\n--- Infeasible Aspiration Test ---")

    assert not tabu.is_admissible(
        7, truck, 11,
        candidate_cost=25,
        global_best_cost=30,
        hard_feasible=False
    )

    print("Infeasible aspiration rejected!")

    print("\n--- Equal Cost Test ---")

    assert not tabu.is_admissible(
        7, truck, 11,
        candidate_cost=30,
        global_best_cost=30,
        hard_feasible=True
    )

    print("Equal cost test passed!")

    print("\n--- Memory Extension Test ---")

    tabu.add_move(7, truck, 12, tenure=5)

    assert tabu.memory[(7, truck)] == 17

    print("Memory extension passed!")

    print("\n--- Expired Memory Cleanup ---")

    removed = tabu.remove_expired(17)

    assert removed == 1
    assert len(tabu.memory) == 0

    print("Memory cleanup passed!")

    print("\n--- Clear Memory Test ---")

    tabu.add_move(1, drone, 20, tenure=3)

    tabu.clear()

    assert len(tabu.memory) == 0

    print("Clear memory passed!")

    print("\n--- Statistics ---")

    print(tabu.summary())

    print("\nALL TABU MEMORY TESTS PASSED!")
