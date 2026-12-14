import heapq
import math

from copy import deepcopy


class ResidualFeasibilityEvaluator:

    def __init__(self, simulator, validator, pair_id, resume_time=None):

        self.simulator = simulator
        self.validator = validator
        self.pair_id = pair_id
        self.resume_time = resume_time

    def evaluate(self, candidate):

        protection = self.validator.validate(
            candidate
        )

        if not protection["feasible"]:

            return self.reject(
                protection["violations"]
            )

        # Create an independent simulation snapshot.

        trial = deepcopy(self.simulator)
        trial.reactive = False

        p = self.pair_id

        trial.routes.solution = deepcopy(candidate)

        trial.solution = trial.routes.solution

        # Remove deferred customers that have been
        # successfully reassigned to the route.

        pair = trial.routes.get_pair(p)

        assigned = set(
            pair.get_truck_customers()
        )

        assigned.update(
            pair.get_drone_customers()
        )

        trial.routes.deferred_by_pair[p].difference_update(
            assigned
        )

        # Only evaluate the affected vehicle pair.

        trial.events = [
            event
            for event in trial.events
            if event[3] == p
        ]

        heapq.heapify(trial.events)

        truck = trial.trucks[p]
        drone = trial.drones[p]

        initial_distance = truck.total_distance
        initial_energy = drone.total_energy_consumed

        pending = trial.routes.get_pending_customers(p)

        # Future customer presence is unknown.
        # Forecast successful future services.

        trial.forced = {
            customer_id: True
            for customer_id in pending
        }

        try:

            if self.resume_time is not None:
                trial.truck_next(p,self.resume_time)
            while trial.events:

                (
                    event_time,
                    _,
                    event_type,
                    event_pair,
                    data
                ) = heapq.heappop(trial.events)

                if event_time > trial.horizon + 1e-9:

                    raise ValueError(
                        "Planning horizon exceeded"
                    )

                trial.dispatch(
                    event_time,
                    event_type,
                    event_pair,
                    data
                )

            if trial.routes.get_residual_truck_route(p) != [0]:
                raise ValueError("Residual route incomplete")
            if trial.routes.get_pending_customers(p):

                raise ValueError(
                    "Remaining customers not served"
                )

            if truck.current_node != 0:

                raise ValueError(
                    "Truck did not return to depot"
                )

            if drone.airborne or not truck.drone_onboard:

                raise ValueError(
                    "Drone not recovered"
                )

            if trial.routes.get_active_sortie(p) is not None:

                raise ValueError(
                    "Uncompleted active sortie"
                )

        except ValueError as exc:

            return self.reject([str(exc)])

        distance = (
            truck.total_distance
            - initial_distance
        )

        energy = (
            drone.total_energy_consumed
            - initial_energy
        )

        truck_rate = float(
            trial.config.get(
                "cost",
                "truck_cost_per_km"
            )
        )

        drone_rate = float(
            trial.config.get(
                "cost",
                "drone_energy_cost_per_wh"
            )
        )

        truck_cost = distance * truck_rate

        drone_cost = energy * drone_rate

        from online_execution import OnlineExecution
        probability_model = OnlineExecution(trial.instance, trial.config)
        expected_recourse = sum(
            (1.0 - probability_model.get_presence_probability(e.customer_id, e.arrival_time))
            * 2.0 * truck_rate * trial.matrix.truck_distance(0, e.customer_id)
            for e in trial.execution.events if e.customer_id in pending
        )
        total_cost = truck_cost + drone_cost + expected_recourse

        if not math.isfinite(total_cost):

            return self.reject(
                ["Invalid residual cost"]
            )

        return {
            "feasible": True,
            "violations": [],
            "z_total": total_cost,
            "z_truck": truck_cost,
            "z_drone": drone_cost,
            "z_fail_expected": expected_recourse,
            "remaining_distance": distance,
            "remaining_energy": energy,
            "completion_time": truck.current_time,
            "pending_customers": [],
            "forecast": True
        }

    def reject(self, violations):

        return {
            "feasible": False,
            "violations": violations,
            "z_total": math.inf,
            "forecast": True
        }