
import math

from tabu_memory import TabuMemory


class TabuNeighborhood:

    def __init__(self, tabu_memory):

        self.tabu_memory = tabu_memory

    def get_assignments(self, solution):

        assignments = {}

        for pair in solution.vehicle_pairs:

            for customer_id in pair.get_truck_customers():

                assignments[customer_id] = (
                    pair.pair_id,
                    "truck"
                )

            for customer_id in pair.get_drone_customers():

                assignments[customer_id] = (
                    pair.pair_id,
                    "drone"
                )

        return assignments

    def predecessors(self, solution):
        result = {}
        for pair in solution.vehicle_pairs:
            for route in [pair.truck_route] + [s.get_route() for s in pair.sorties]:
                customers = route[1:-1]
                for pred, customer in zip(route, customers):
                    result[customer] = pred
        return result

    def detect_moves(
        self,
        current_solution,
        candidate_solution
    ):

        current = self.get_assignments(
            current_solution
        )

        candidate = self.get_assignments(
            candidate_solution
        )

        if current.keys() != candidate.keys():
            raise ValueError(
                "Customer sets must be identical"
            )

        moves = []

        for customer_id in sorted(current):

            previous = current[customer_id]
            target = candidate[customer_id]

            if previous != target:

                moves.append({
                    "customer_id": customer_id,
                    "previous_assignment": previous,
                    "target_assignment": target
                })

        old_pred = self.predecessors(current_solution)
        new_pred = self.predecessors(candidate_solution)
        for customer in sorted(current):
            if (current[customer] == candidate[customer]
                    and old_pred.get(customer) != new_pred.get(customer)):
                moves.append(dict(customer_id=customer,
                    previous_assignment=("arc", old_pred[customer]),
                    target_assignment=("arc", new_pred[customer]),
                    kind="arc"))
        return moves

    def check_candidate(
        self,
        moves,
        iteration,
        candidate_cost,
        global_best_cost,
        hard_feasible,
        allow_relaxed=False
    ):

        if (
            (not hard_feasible and not allow_relaxed)
            or not math.isfinite(candidate_cost)
        ):

            return {
                "admissible": False,
                "tabu": False,
                "aspiration": False,
                "reason": "infeasible"
            }

        tabu_moves = [

            move for move in moves

            if self.tabu_memory.is_tabu(
                move["customer_id"],
                move["target_assignment"],
                iteration
            )
        ]

        if not tabu_moves:

            return {
                "admissible": True,
                "tabu": False,
                "aspiration": False,
                "reason": "allowed"
            }

        aspiration = (
            self.tabu_memory.check_aspiration(
                candidate_cost,
                global_best_cost,
                hard_feasible
            )
        )

        if aspiration:

            self.tabu_memory.statistics[
                "aspiration_acceptances"
            ] += 1

        else:

            self.tabu_memory.statistics[
                "tabu_rejections"
            ] += 1

        return {
            "admissible": aspiration,
            "tabu": True,
            "aspiration": aspiration,
            "reason": (
                "aspiration"
                if aspiration
                else "tabu"
            )
        }

    def select_best_candidate(
        self,
        current_solution,
        candidates,
        iteration,
        global_best_cost,
        allow_relaxed=False
    ):

        self.tabu_memory.remove_expired(
            iteration
        )

        admissible = []

        for candidate in candidates:

            if not candidate.get(
                "complete", False
            ):
                continue

            if not candidate.get("hard_feasible", False) and not (allow_relaxed and candidate.get("relaxed_feasible", False)):
                continue

            moves = self.detect_moves(
                current_solution,
                candidate["solution"]
            )

            decision = self.check_candidate(
                moves=moves,
                iteration=iteration,
                candidate_cost=candidate["cost"],
                global_best_cost=global_best_cost,
                hard_feasible=candidate["hard_feasible"],
                allow_relaxed=allow_relaxed
            )

            if decision["admissible"]:

                admissible.append({
                    **candidate,
                    "moves": moves,
                    "tabu_decision": decision
                })

        if not admissible:
            return None

        return min(
            admissible,
            key=lambda item: item["cost"]
        )

    def register_accepted_moves(
        self,
        moves,
        iteration,
        tenure=None
    ):

        registered = []

        for move in moves:

            expiration = (
                self.tabu_memory.add_move(
                    customer_id=move["customer_id"],
                    previous_assignment=move[
                        "previous_assignment"
                    ],
                    iteration=iteration,
                    tenure=tenure
                )
            )

            registered.append({
                **move,
                "expiration": expiration
            })

        return registered


# ==========================================
# TESTS
# ==========================================

if __name__ == "__main__":

    from types import SimpleNamespace

    def make_solution(truck, drone):

        pair = SimpleNamespace(
            pair_id=1,
            truck_route=[0, *truck, 0],
            sorties=[SimpleNamespace(get_route=lambda: [truck[0], *drone, truck[-1]])] if drone else [],
            get_truck_customers=lambda: truck,
            get_drone_customers=lambda: drone
        )

        return SimpleNamespace(
            vehicle_pairs=[pair]
        )

    memory = TabuMemory(seed=0)

    neighborhood = TabuNeighborhood(memory)

    current = make_solution(
        [1, 2, 3],
        [4]
    )

    candidate = make_solution(
        [1, 3],
        [2, 4]
    )

    print("\n--- Assignment Test ---")

    assignments = neighborhood.get_assignments(
        current
    )

    assert assignments[2] == (1, "truck")
    assert assignments[4] == (1, "drone")

    print("Assignment test passed!")

    print("\n--- Move Detection Test ---")

    moves = neighborhood.detect_moves(
        current,
        candidate
    )

    assert len([m for m in moves if m.get("kind") != "arc"]) == 1
    assert moves[0]["customer_id"] == 2

    print("Move detection passed!")

    print("\n--- Multiple Moves Test ---")

    swapped = make_solution(
        [1, 3, 4],
        [2]
    )

    multiple = neighborhood.detect_moves(
        current,
        swapped
    )

    assert len([m for m in multiple if m.get("kind") != "arc"]) == 2

    print("Multiple moves passed!")

    print("\n--- Register Moves Test ---")

    registered = (
        neighborhood.register_accepted_moves(
            moves,
            iteration=10,
            tenure=4
        )
    )

    assert registered[0]["expiration"] == 14

    assert memory.is_tabu(
        2, (1, "truck"), 11
    )

    print("Register moves passed!")

    print("\n--- Reverse Move Rejection ---")

    reverse = neighborhood.detect_moves(
        candidate,
        current
    )

    result = neighborhood.check_candidate(
        reverse, 11, 32, 30, True
    )

    assert not result["admissible"]

    print("Reverse move rejected!")

    print("\n--- Aspiration Test ---")

    result = neighborhood.check_candidate(
        reverse, 11, 28, 30, True
    )

    assert result["admissible"]
    assert result["aspiration"]

    print("Aspiration passed!")

    print("\n--- Infeasible Candidate Test ---")

    result = neighborhood.check_candidate(
        reverse, 11, 20, 30, False
    )

    assert not result["admissible"]

    print("Infeasible candidate rejected!")

    print("\n--- Candidate Selection Test ---")

    candidates = [
        {
            "solution": current,
            "cost": 28,
            "hard_feasible": True,
            "complete": True
        },
        {
            "solution": swapped,
            "cost": 32,
            "hard_feasible": True,
            "complete": True
        },
        {
            "solution": current,
            "cost": 20,
            "hard_feasible": False,
            "complete": True
        }
    ]

    best = neighborhood.select_best_candidate(
        candidate,
        candidates,
        iteration=11,
        global_best_cost=30
    )

    assert best["cost"] == 28
    assert best["tabu_decision"]["aspiration"]

    print("Candidate selection passed!")

    print("\n--- Worse Solution Acceptance ---")

    best = neighborhood.select_best_candidate(
        candidate,
        [candidates[1]],
        iteration=11,
        global_best_cost=30
    )

    assert best["cost"] == 32

    print("Worse solution acceptance passed!")

    print("\n--- No Admissible Candidate Test ---")

    blocked = {
        "solution": current,
        "cost": 35,
        "hard_feasible": True,
        "complete": True
    }

    best = neighborhood.select_best_candidate(
        candidate,
        [blocked],
        iteration=11,
        global_best_cost=30
    )

    assert best is None

    print("No admissible candidate passed!")

    print("\n--- Incomplete Candidate Test ---")

    incomplete = {
        "solution": current,
        "cost": 10,
        "hard_feasible": True,
        "complete": False
    }

    best = neighborhood.select_best_candidate(
        candidate,
        [incomplete],
        iteration=11,
        global_best_cost=30
    )

    assert best is None

    print("Incomplete candidate rejected!")

    print("\n--- Expired Tabu Test ---")

    best = neighborhood.select_best_candidate(
        candidate,
        [blocked],
        iteration=14,
        global_best_cost=30
    )

    assert best is not None

    print("Expired tabu passed!")

    print("\nALL TABU NEIGHBORHOOD TESTS PASSED!")
