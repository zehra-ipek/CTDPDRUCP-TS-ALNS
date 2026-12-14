import math
from time import perf_counter

class TimeBudgetExceeded(Exception):
    pass
class TimeBudget:

    def __init__(self, seconds=None):

        if seconds is not None:
            seconds = float(seconds)

            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError("Invalid time budget")

        self.seconds = seconds
        self.start_time = perf_counter()

        self.deadline = (
            None if seconds is None
            else self.start_time + seconds
        )

    def expired(self):

        return (
            self.deadline is not None
            and perf_counter() >= self.deadline
        )

    def elapsed(self):

        return perf_counter() - self.start_time

    def remaining(self):

        if self.deadline is None:
            return math.inf

        return max(0.0, self.deadline - perf_counter())
    def check(self):
        if self.expired():
            raise TimeBudgetExceeded(
                "Optimization time budget exceeded"
            )
# Context-local deadline for nested transactional operators.
from contextvars import ContextVar
_active_budget = ContextVar('active_optimization_budget', default=None)

def check_active_budget():
    budget = _active_budget.get()
    if budget is not None:
        budget.check()

def bounded_call(budget, operation, *args, cancelled=None, **kwargs):
    if budget is None or budget.deadline is None:
        return operation(*args, **kwargs)
    token = _active_budget.set(budget)
    try:
        budget.check()
        return operation(*args, **kwargs)
    except TimeBudgetExceeded:
        return cancelled
    finally:
        _active_budget.reset(token)
