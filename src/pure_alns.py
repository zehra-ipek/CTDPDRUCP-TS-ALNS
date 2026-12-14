from alns import ALNS
from objective import ObjectiveCalculator


class PureALNS:

    def __init__(self, instance, config, matrix, seed=0):

        self.instance = instance
        self.config = config
        self.matrix = matrix
        self.seed = seed

    def run(
        self,
        initial_solution=None,
        iterations=None,
        verbose=False,
        time_budget=None
    ):

        result = ALNS(
            self.instance,
            self.config,
            self.matrix,
            seed=self.seed
        ).run(
            initial_solution=initial_solution,
            iterations=iterations,
            allow_relaxed=True,
            enable_cross_cluster=True,
            verbose=verbose,
            time_budget=time_budget
        )

        final = ObjectiveCalculator(
            self.instance,
            self.config,
            self.matrix
        ).evaluate(result["solution"])

        result.update(
            algorithm="Pure ALNS",
            objective=final,
            final_cost=final["z_total"],
            best_cost=final["z_total"],
            feasible=final["feasible"],
            complete=not result["solution"].unserved_customers
        )

        result["success"] = (
            result["feasible"]
            and result["complete"]
        )

        return result