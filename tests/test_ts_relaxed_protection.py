
import pytest
from unittest.mock import Mock
import random
from types import SimpleNamespace

from tabu_memory import TabuMemory
from ts_alns import TSALNS

from tabu_neighborhood import TabuNeighborhood


@pytest.fixture
def neighborhood():

    engine = TabuNeighborhood.__new__(
        TabuNeighborhood
    )

    engine.tabu_memory = Mock()

    engine.tabu_memory.statistics = {
        "aspiration_acceptances": 0,
        "tabu_rejections": 0
    }

    engine.tabu_memory.is_tabu.return_value = False

    return engine


def test_hard_candidate_allowed(neighborhood):

    result = neighborhood.check_candidate(
        moves=[],
        iteration=1,
        candidate_cost=35,
        global_best_cost=40,
        hard_feasible=True,
        allow_relaxed=False
    )

    assert result["admissible"]


def test_relaxed_candidate_allowed(neighborhood):

    result = neighborhood.check_candidate(
        moves=[],
        iteration=1,
        candidate_cost=35,
        global_best_cost=40,
        hard_feasible=False,
        allow_relaxed=True
    )

    assert result["admissible"]

    assert not result["aspiration"]


def test_relaxed_candidate_rejected_in_strict_mode(
    neighborhood
):

    result = neighborhood.check_candidate(
        moves=[],
        iteration=1,
        candidate_cost=35,
        global_best_cost=40,
        hard_feasible=False,
        allow_relaxed=False
    )

    assert not result["admissible"]

    assert result["reason"] == "infeasible"


@pytest.mark.parametrize(
    "cost",
    [float("inf"), float("-inf"), float("nan")]
)
def test_nonfinite_candidate_rejected(
    neighborhood,
    cost
):

    result = neighborhood.check_candidate(
        moves=[],
        iteration=1,
        candidate_cost=cost,
        global_best_cost=40,
        hard_feasible=False,
        allow_relaxed=True
    )

    assert not result["admissible"]


def test_physical_violation_rejected(neighborhood):

    candidate = {
        "solution": object(),
        "cost": 20,
        "complete": True,
        "hard_feasible": False,
        "relaxed_feasible": False
    }

    result = neighborhood.select_best_candidate(
        current_solution=object(),
        candidates=[candidate],
        iteration=1,
        global_best_cost=40,
        allow_relaxed=True
    )

    assert result is None


def test_incomplete_candidate_rejected(neighborhood):

    candidate = {
        "solution": object(),
        "cost": 20,
        "complete": False,
        "hard_feasible": False,
        "relaxed_feasible": True
    }

    result = neighborhood.select_best_candidate(
        current_solution=object(),
        candidates=[candidate],
        iteration=1,
        global_best_cost=40,
        allow_relaxed=True
    )

    assert result is None

@pytest.mark.parametrize(
    "cost, hard, expected",
    [
        (35, True, True),
        (35, False, False),
        (40, True, False),
        (45, True, False),
        (45, False, False)
    ]
)
def test_real_aspiration(cost, hard, expected):

    memory = TabuMemory.__new__(TabuMemory)

    result = memory.check_aspiration(
        candidate_cost=cost,
        global_best_cost=40,
        hard_feasible=hard
    )

    assert result == expected


def test_tabu_relaxed_candidate_rejected(neighborhood):

    memory = TabuMemory.__new__(TabuMemory)

    neighborhood.tabu_memory.is_tabu.return_value = True

    neighborhood.tabu_memory.check_aspiration.side_effect = (
        memory.check_aspiration
    )

    moves = [
        {
            "customer_id": 7,
            "target_assignment": ("arc", 3)
        }
    ]

    result = neighborhood.check_candidate(
        moves=moves,
        iteration=1,
        candidate_cost=30,
        global_best_cost=40,
        hard_feasible=False,
        allow_relaxed=True
    )

    assert not result["admissible"]
    assert result["tabu"]
    assert not result["aspiration"]

    assert neighborhood.tabu_memory.statistics[
        "tabu_rejections"
    ] == 1


def test_tabu_hard_improving_candidate_allowed(
    neighborhood
):

    memory = TabuMemory.__new__(TabuMemory)

    neighborhood.tabu_memory.is_tabu.return_value = True

    neighborhood.tabu_memory.check_aspiration.side_effect = (
        memory.check_aspiration
    )

    result = neighborhood.check_candidate(
        moves=[
            {
                "customer_id": 7,
                "target_assignment": ("arc", 3)
            }
        ],
        iteration=1,
        candidate_cost=30,
        global_best_cost=40,
        hard_feasible=True,
        allow_relaxed=True
    )

    assert result["admissible"]
    assert result["tabu"]
    assert result["aspiration"]

    assert neighborhood.tabu_memory.statistics[
        "aspiration_acceptances"
    ] == 1

@pytest.fixture
def ts_engine():

    engine = TSALNS.__new__(TSALNS)

    engine.rng = random.Random(0)

    engine.adaptive_selection = False
    engine.diversified_repair = True
    engine.hybrid_repair = False

    engine.alns = Mock()

    engine.alns.destroy.get_removable_customers.return_value = [
        1, 2, 3, 4, 5
    ]

    engine.solution_signature = (
        lambda solution: solution.signature
    )

    engine.evaluate = Mock()

    return engine


@pytest.mark.parametrize(
    "violation, expected",
    [
        (5.0, True),
        (14.999, True),
        (15.0, True),
        (15.001, False),
        (16.0, False),
        (41.0, False)
    ]
)
def test_temporal_boundary(
    ts_engine,
    violation,
    expected
):

    current = SimpleNamespace(
        signature="current",
        vehicle_pairs=[]
    )

    candidate = SimpleNamespace(
        signature="candidate",
        vehicle_pairs=[]
    )

    ts_engine.alns.generate_candidate.return_value = {
        "success": True,
        "solution": candidate
    }

    ts_engine.alns.hierarchy.evaluate.return_value = {
        "structural_feasible": True,
        "relaxed_feasible": True,
        "hard_feasible": False,
        "complete": True,
        "time_violation": violation,
        "z_total": 30 + 10 * violation
    }

    candidates, attempts = (
        ts_engine.generate_neighborhood(
            current,
            neighborhood_size=1,
            global_best_cost=40
        )
    )

    counts = (
        ts_engine.last_neighborhood_diagnostics[
            "counts"
        ]
    )

    if expected:

        assert len(candidates) == 1
        assert attempts == 1

        assert candidates[0]["relaxed_feasible"]
        assert not candidates[0]["hard_feasible"]

        assert counts["relaxed_generated"] == 1

    else:

        assert candidates == []

        assert counts["time_limit_rejected"] == 1

    ts_engine.evaluate.assert_not_called()


@pytest.mark.parametrize(
    "structural, expected_reason",
    [
        (False, "structural_rejected"),
        (True, "physical_rejected")
    ]
)
def test_invalid_candidate_generation(
    ts_engine,
    structural,
    expected_reason
):

    current = SimpleNamespace(
        signature="current",
        vehicle_pairs=[]
    )

    candidate = SimpleNamespace(
        signature="candidate",
        vehicle_pairs=[]
    )

    ts_engine.alns.generate_candidate.return_value = {
        "success": True,
        "solution": candidate
    }

    ts_engine.alns.hierarchy.evaluate.return_value = {
        "structural_feasible": structural,
        "relaxed_feasible": False,
        "hard_feasible": False,
        "complete": True,
        "time_violation": None,
        "z_total": float("inf")
    }

    candidates, attempts = (
        ts_engine.generate_neighborhood(
            current,
            neighborhood_size=1
        )
    )

    assert candidates == []

    counts = (
        ts_engine.last_neighborhood_diagnostics[
            "counts"
        ]
    )

    assert counts[expected_reason] == 1

    ts_engine.evaluate.assert_not_called()

def test_relaxed_move_preserves_global_best(monkeypatch):

    import ts_alns

    engine = TSALNS.__new__(TSALNS)

    engine.instance = SimpleNamespace(customers=[])
    engine.config = Mock()
    engine.matrix = Mock()
    engine.seed = 0

    engine.reset = Mock()

    engine.parameters = {
        "max_iterations": 1,
        "neighborhood_size": 1,
        "alns_iterations": 1,
        "early_stopping": 10,
        "cross_frequency": 10,
        "kick_threshold": 8,
        "max_kicks": 0,
        "kick_ratio_min": 0.20,
        "kick_ratio_max": 0.25
    }

    engine.alns = Mock()
    engine.alns.repair.rcl_size = 3
    engine.alns.repair.hybrid_statistics = {
        "greedy": 0,
        "diversified": 0
    }

    engine.operator_selector = Mock()
    engine.operator_selector.statistics.return_value = {}

    engine.memory = Mock()
    engine.memory.memory = {}
    engine.memory.statistics = {}

    engine.neighborhood = Mock()

    initial = SimpleNamespace(
        signature="hard_initial",
        vehicle_pairs=[]
    )

    relaxed = SimpleNamespace(
        signature="relaxed_candidate",
        vehicle_pairs=[]
    )

    hard_eval = {
        "feasible": True,
        "hard_feasible": True,
        "complete": True,
        "z_total": 40.0
    }

    relaxed_eval = {
        "feasible": False,
        "hard_feasible": False,
        "relaxed_feasible": True,
        "complete": True,
        "time_violation": 0.5,
        "z_total": 35.0
    }

    engine.initialize_solution = Mock(
        return_value=(initial, hard_eval)
    )

    engine.intensify = Mock(return_value=None)

    engine.solution_signature = (
        lambda solution: solution.signature
    )

    engine.evaluate = Mock(
        side_effect=lambda solution: (
            hard_eval
            if solution.signature == "hard_initial"
            else relaxed_eval
        )
    )

    vpe = Mock()
    vpe.run.return_value = {"accepted": False}

    monkeypatch.setattr(
        ts_alns,
        "VehiclePairElimination",
        Mock(return_value=vpe)
    )

    candidate = {
        "solution": relaxed,
        "cost": 35.0,
        "hard_feasible": False,
        "relaxed_feasible": True,
        "complete": True,
        "objective": relaxed_eval
    }

    engine.last_neighborhood_diagnostics = {
        "counts": {"relaxed_generated": 1},
        "by_operator": {},
        "by_q": {}
    }

    engine.generate_neighborhood = Mock(
        return_value=([candidate], 1)
    )

    engine.neighborhood.select_best_candidate.return_value = (
        candidate
    )

    engine.neighborhood.detect_moves.return_value = []

    result = engine.run(
        max_iterations=1,
        neighborhood_size=1,
        alns_iterations=1,
        verbose=False,
        diversified_repair=True
    )

    assert result["statistics"]["relaxed_moves"] == 1

    assert result["final_cost"] == 40.0

    assert result["best_solution"].signature == "hard_initial"

    assert result["current_solution"].signature == (
        "relaxed_candidate"
    )

    assert result["history"][-1]["current_cost"] == 35.0

    assert result["history"][-1]["best_cost"] == 40.0

    assert result["feasible"]
    assert result["complete"]
    assert result["success"]

    assert engine.intensify.call_count == 1

