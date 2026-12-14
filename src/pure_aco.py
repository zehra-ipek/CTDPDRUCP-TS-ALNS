from time_budget import bounded_call
from copy import deepcopy
from time import perf_counter

from aco import ACO
from efprc import EFPRC
from objective import ObjectiveCalculator


class PureACO:

    def __init__(self, instance, config, matrix, seed=0):

        self.instance = instance
        self.config = config
        self.matrix = matrix
        self.seed = seed

    def run(
        self,
        initial_solution=None,
        iterations=None,
        ant_count=None,
        verbose=False,
        time_budget=None
    ):

        start = perf_counter()

        aco = ACO(
            self.instance,
            self.config,
            self.matrix,
            self.seed
        )

        objective = ObjectiveCalculator(
            self.instance,
            self.config,
            self.matrix
        )

        if initial_solution is None:

            result = EFPRC(
                self.instance,
                self.config,
                self.matrix,
                seed=self.seed
            ).run()

            if not result["success"]:
                raise ValueError("EFPRC failed")

            initial_solution = result["solution"]

        initial = deepcopy(initial_solution)

        ev = objective.evaluate(initial)

        if not ev["feasible"] or initial.unserved_customers:
            raise ValueError("Invalid initial solution")

        best = deepcopy(initial)
        best_cost = ev["z_total"]

        clusters = {
            p.pair_id: sorted(
                p.get_truck_customers()
                + p.get_drone_customers()
            )
            for p in initial.vehicle_pairs
        }

        iterations = (
            aco.max_iterations
            if iterations is None
            else iterations
        )

        ant_count = (
            aco.ant_count
            if ant_count is None
            else ant_count
        )

        if min(iterations, ant_count) < 1:
            raise ValueError("Positive budget required")

        history = []

        stop_reason = "max_iterations"

        ants_completed = 0

        for i in range(iterations):

            if time_budget is not None and time_budget.expired():

                stop_reason = "time_budget"
                break

            previous = best_cost

            iteration_best = None
            iteration_cost = float("inf")

            iteration_ants = 0

            for _ in range(ant_count):

                if time_budget is not None and time_budget.expired():

                    stop_reason = "time_budget"
                    break

                ant = bounded_call(time_budget, aco.construct_ant, clusters)
                if ant is None:
                    stop_reason = "time_budget"
                    break

                ants_completed += 1
                iteration_ants += 1

                if ant["success"] and ant["cost"] < iteration_cost:

                    iteration_best = deepcopy(
                        ant["solution"]
                    )

                    iteration_cost = ant["cost"]

            # Preserve improvements before stopping

            if iteration_cost < best_cost:

                best = deepcopy(iteration_best)
                best_cost = iteration_cost

            # Do not start new pheromone operations
            # after the deadline

            if time_budget is not None and time_budget.expired():

                stop_reason = "time_budget"

                if iteration_ants > 0:
                    history.append(best_cost)

                break

            if iteration_best is not None:

                aco.update_pheromones(
                    iteration_best,
                    iteration_cost,
                    best,
                    best_cost
                )

            else:

                aco.evaporate()

            event = aco.register_iteration(
                iteration_cost,
                previous
            )

            history.append(best_cost)

            if verbose:

                print(
                    f"Pure ACO {i + 1}/{iterations}: "
                    f"{best_cost:.6f}",
                    flush=True
                )

            if event["should_stop"]:

                stop_reason = "stagnation"
                break

        final = objective.evaluate(best)

        return dict(
            algorithm="Pure ACO",
            success=(
                final["feasible"]
                and not best.unserved_customers
            ),
            feasible=final["feasible"],
            complete=not best.unserved_customers,
            solution=best,
            initial_solution=initial,
            initial_cost=ev["z_total"],
            final_cost=final["z_total"],
            best_cost=final["z_total"],
            objective=final,
            elapsed_time=perf_counter() - start,
            iterations=len(history),
            best_history=history,
            stop_reason=stop_reason,
            ants_completed=ants_completed,
            statistics=dict(aco.statistics)
        )