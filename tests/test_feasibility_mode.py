import pytest

from types import SimpleNamespace
from unittest.mock import Mock

from alns import ALNS


def create_engine():

    engine = ALNS.__new__(ALNS)

    engine.strict_destroy_objective = object()
    engine.strict_repair_objective = object()
    engine.relaxed_adapter = object()

    engine.destroy = SimpleNamespace(
        objective=engine.strict_destroy_objective
    )

    engine.repair = SimpleNamespace(
        objective=engine.strict_repair_objective,
        diversified_repair=False,
        hybrid_repair=False,
        greedy_probability=0.30
    )

    engine.allow_relaxed = False

    return engine


def test_strict_to_relaxed():

    engine = create_engine()

    engine.configure_mode(True)

    assert engine.allow_relaxed is True

    assert engine.destroy.objective is engine.relaxed_adapter
    assert engine.repair.objective is engine.relaxed_adapter


def test_relaxed_to_strict():

    engine = create_engine()

    engine.configure_mode(True)
    engine.configure_mode(False)

    assert engine.allow_relaxed is False

    assert (
        engine.destroy.objective
        is engine.strict_destroy_objective
    )

    assert (
        engine.repair.objective
        is engine.strict_repair_objective
    )


def test_repeated_mode_switching():

    engine = create_engine()

    for _ in range(100):

        engine.configure_mode(True)

        assert engine.destroy.objective is engine.relaxed_adapter
        assert engine.repair.objective is engine.relaxed_adapter

        engine.configure_mode(False)

        assert (
            engine.destroy.objective
            is engine.strict_destroy_objective
        )

        assert (
            engine.repair.objective
            is engine.strict_repair_objective
        )


@pytest.mark.parametrize("previous_mode", [True, False])
@pytest.mark.parametrize("requested_mode", [True, False])
def test_candidate_mode_restoration(
    previous_mode,
    requested_mode
):

    engine = create_engine()

    engine.configure_mode(previous_mode)

    solution = SimpleNamespace(
        unserved_customers=[]
    )

    def mock_destroy(*args, **kwargs):

        assert engine.allow_relaxed is requested_mode

        expected = (
            engine.relaxed_adapter
            if requested_mode
            else engine.strict_destroy_objective
        )

        assert engine.destroy.objective is expected

        return {
            "structural_feasible": True,
            "removed_count": 1,
            "solution": solution
        }

    def mock_repair(*args, **kwargs):

        expected = (
            engine.relaxed_adapter
            if requested_mode
            else engine.strict_repair_objective
        )

        assert engine.repair.objective is expected

        return {
            "success": True,
            "solution": solution
        }

    engine.destroy.destroy = mock_destroy
    engine.repair.repair = mock_repair

    result = engine.generate_candidate(
        solution,
        destroy_operator="D1",
        repair_operator="R1",
        q=1,
        allow_relaxed=requested_mode,
        diversified_repair=True
    )

    assert result["success"] is True
    assert engine.allow_relaxed is previous_mode
    assert engine.repair.diversified_repair is False

    expected_destroy = (
        engine.relaxed_adapter
        if previous_mode
        else engine.strict_destroy_objective
    )

    expected_repair = (
        engine.relaxed_adapter
        if previous_mode
        else engine.strict_repair_objective
    )

    assert engine.destroy.objective is expected_destroy
    assert engine.repair.objective is expected_repair


def test_early_return_restoration():

    engine = create_engine()

    engine.configure_mode(True)

    engine.destroy.destroy = Mock(
        return_value={
            "structural_feasible": False,
            "solution": None
        }
    )

    result = engine.generate_candidate(
        None,
        destroy_operator="D1",
        repair_operator="R1",
        q=1,
        allow_relaxed=False
    )

    assert result["success"] is False
    assert engine.allow_relaxed is True
    assert engine.destroy.objective is engine.relaxed_adapter
    assert engine.repair.objective is engine.relaxed_adapter


def test_exception_restoration():

    engine = create_engine()

    engine.configure_mode(True)

    engine.destroy.destroy = Mock(
        side_effect=RuntimeError("Test exception")
    )

    with pytest.raises(RuntimeError):

        engine.generate_candidate(
            None,
            destroy_operator="D1",
            repair_operator="R1",
            q=1,
            allow_relaxed=False,
            diversified_repair=True
        )

    assert engine.allow_relaxed is True
    assert engine.destroy.objective is engine.relaxed_adapter
    assert engine.repair.objective is engine.relaxed_adapter
    assert engine.repair.diversified_repair is False