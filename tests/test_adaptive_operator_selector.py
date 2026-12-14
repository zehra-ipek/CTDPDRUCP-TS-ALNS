import math

from adaptive_operator_selector import AdaptiveOperatorSelector


def test_initialization():

    selector = AdaptiveOperatorSelector(seed=0)

    assert len(selector.weights) == 12
    assert all(w == 1.0 for w in selector.weights.values())
    assert all(u == 0 for u in selector.usage.values())


def test_positive_reward():

    selector = AdaptiveOperatorSelector(seed=0)

    selector.update("D1", "R1", 10.0)

    assert math.isclose(
        selector.weights[("D1", "R1")],
        2.8
    )


def test_zero_reward():

    selector = AdaptiveOperatorSelector(seed=0)

    selector.update("D1", "R1", 0.0)

    assert math.isclose(
        selector.weights[("D1", "R1")],
        0.8
    )


def test_minimum_weight():

    selector = AdaptiveOperatorSelector(seed=0)

    for _ in range(100):
        selector.update("D1", "R1", 0.0)

    assert selector.weights[("D1", "R1")] == 0.1


def test_adaptive_selection():

    selector = AdaptiveOperatorSelector(seed=0)

    for _ in range(100):
        selector.update("D1", "R1", 10.0)

    for _ in range(1000):
        selector.select()

    assert selector.usage[("D1", "R1")] > max(
        usage
        for pair, usage in selector.usage.items()
        if pair != ("D1", "R1")
    )


def test_reproducibility():

    first = AdaptiveOperatorSelector(seed=42)
    second = AdaptiveOperatorSelector(seed=42)

    for _ in range(100):

        pair1 = first.select()
        pair2 = second.select()

        assert pair1 == pair2

        first.update(*pair1, 5.0)
        second.update(*pair2, 5.0)

    assert first.get_statistics() == second.get_statistics()


def test_statistics():

    selector = AdaptiveOperatorSelector(seed=0)

    for _ in range(100):

        pair = selector.select()
        selector.update(*pair, 1.0)

    statistics = selector.get_statistics()

    assert sum(
        item["usage"]
        for item in statistics.values()
    ) == 100

    assert math.isclose(
        sum(
            item["probability"]
            for item in statistics.values()
        ),
        1.0
    )

    assert sum(
        item["total_reward"]
        for item in statistics.values()
    ) == 100.0