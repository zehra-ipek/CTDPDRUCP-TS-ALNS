import random

from repair_operators import RepairOperators


def create_repairer(seed=0):

    repairer = RepairOperators.__new__(RepairOperators)

    repairer.rng = random.Random(seed)
    repairer.hybrid_rng = random.Random(seed)

    repairer.diversified_repair = True
    repairer.hybrid_repair = True

    repairer.rcl_size = 3
    repairer.greedy_probability = 0.30

    repairer.hybrid_statistics = {
        "greedy": 0,
        "diversified": 0
    }

    return repairer


def test_stagnation_adaptation():

    repairer = create_repairer()

    assert repairer.update_hybrid_probability(0) == 0.30
    assert repairer.update_hybrid_probability(3) == 0.30

    assert repairer.update_hybrid_probability(4) == 0.15
    assert repairer.update_hybrid_probability(7) == 0.15

    assert repairer.update_hybrid_probability(8) == 0.05
    assert repairer.update_hybrid_probability(18) == 0.05

    assert repairer.update_hybrid_probability(0) == 0.30


def test_pure_greedy():

    repairer = create_repairer()

    repairer.greedy_probability = 1.0

    options = [1, 2, 3, 4, 5]

    for _ in range(100):

        assert repairer.select_rcl_candidate(options) == 1

    assert repairer.hybrid_statistics["greedy"] == 100
    assert repairer.hybrid_statistics["diversified"] == 0


def test_pure_diversified():

    repairer = create_repairer()

    repairer.greedy_probability = 0.0

    options = [1, 2, 3, 4, 5]

    results = [
        repairer.select_rcl_candidate(options)
        for _ in range(100)
    ]

    assert set(results).issubset({1, 2, 3})
    assert len(set(results)) > 1

    assert repairer.hybrid_statistics["greedy"] == 0
    assert repairer.hybrid_statistics["diversified"] == 100


def test_hybrid_distribution():

    repairer = create_repairer(seed=42)

    repairer.greedy_probability = 0.30

    for _ in range(10000):

        repairer.select_rcl_candidate([1, 2, 3, 4])

    statistics = repairer.hybrid_statistics

    greedy_rate = statistics["greedy"] / 10000

    assert 0.27 <= greedy_rate <= 0.33

    assert (
        statistics["greedy"]
        + statistics["diversified"]
        == 10000
    )


def test_reproducibility():

    first = create_repairer(seed=42)
    second = create_repairer(seed=42)

    options = [1, 2, 3, 4, 5]

    results_first = [
        first.select_rcl_candidate(options)
        for _ in range(100)
    ]

    results_second = [
        second.select_rcl_candidate(options)
        for _ in range(100)
    ]

    assert results_first == results_second

    assert (
        first.hybrid_statistics
        == second.hybrid_statistics
    )


def test_disabled_hybrid():

    repairer = create_repairer()

    repairer.hybrid_repair = False
    repairer.diversified_repair = False

    for _ in range(100):

        assert repairer.select_rcl_candidate([1, 2, 3]) == 1

    assert repairer.hybrid_statistics["greedy"] == 0
    assert repairer.hybrid_statistics["diversified"] == 0


def test_e2_behavior_preserved():

    repairer = create_repairer(seed=42)

    repairer.hybrid_repair = False
    repairer.diversified_repair = True

    reference_rng = random.Random(42)

    options = [1, 2, 3, 4, 5]

    for _ in range(100):

        assert (
            repairer.select_rcl_candidate(options)
            == reference_rng.choice(options[:3])
        )

    assert repairer.hybrid_statistics["greedy"] == 0
    assert repairer.hybrid_statistics["diversified"] == 0


def test_edge_cases():

    repairer = create_repairer()

    assert repairer.select_rcl_candidate([]) is None

    for _ in range(100):

        assert repairer.select_rcl_candidate([1]) == 1

        assert repairer.select_rcl_candidate([1, 2]) in {1, 2}