import random

from repair_operators import RepairOperators


def create_repair(seed=0, enabled=False, rcl_size=3):

    repair = RepairOperators.__new__(RepairOperators)

    repair.rng = random.Random(seed)
    repair.diversified_repair = enabled
    repair.rcl_size = rcl_size

    repair.hybrid_repair = False

    return repair


def test_disabled_mode():

    repair = create_repair(enabled=False)

    options = [10, 20, 30, 40, 50]

    for _ in range(100):
        assert repair.select_rcl_candidate(options) == 10

    print("Disabled mode passed!")


def test_rcl_boundaries():

    repair = create_repair(enabled=True)

    options = [10, 20, 30, 40, 50]

    selected = [
        repair.select_rcl_candidate(options)
        for _ in range(100)
    ]

    assert all(value in options[:3] for value in selected)
    assert len(set(selected)) > 1

    print("RCL boundaries passed!")
    print("Selected candidates:", sorted(set(selected)))


def test_reproducibility():

    repair1 = create_repair(seed=42, enabled=True)
    repair2 = create_repair(seed=42, enabled=True)

    options = [10, 20, 30, 40, 50]

    sequence1 = [
        repair1.select_rcl_candidate(options)
        for _ in range(100)
    ]

    sequence2 = [
        repair2.select_rcl_candidate(options)
        for _ in range(100)
    ]

    assert sequence1 == sequence2

    print("Seed reproducibility passed!")


def test_edge_cases():

    repair = create_repair(enabled=True)

    assert repair.select_rcl_candidate([]) is None
    assert repair.select_rcl_candidate([10]) == 10

    for _ in range(100):
        assert repair.select_rcl_candidate([10, 20]) in [10, 20]

    repair.rcl_size = 1

    for _ in range(100):
        assert repair.select_rcl_candidate([10, 20, 30]) == 10

    print("Edge cases passed!")


if __name__ == "__main__":

    test_disabled_mode()
    test_rcl_boundaries()
    test_reproducibility()
    test_edge_cases()

    print("\nALL DIVERSIFIED REPAIR TESTS PASSED!")