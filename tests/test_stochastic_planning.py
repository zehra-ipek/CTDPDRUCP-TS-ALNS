from copy import deepcopy

from config import Config
from models import Customer, Truck, Drone, Depot, Instance
from distance import DistanceMatrix
from stochastic_planning import build_plans
from monte_carlo import run_trials


def test_stochastic_planning(config_path):

    c = Config(config_path)

    original = deepcopy(c.data)

    i = Instance(
        Depot(0, 0, 0),
        tuple(
            Customer(
                k,
                k * .1,
                0,
                "delivery",
                1,
                (0, 480),
                10,
                (.6,) * 8,
                False
            )
            for k in range(1, 5)
        ),
        (Truck(1, .5, 100),),
        (Drone(1, 1, 9, 12, 500, 1, 1),),
        1,
        1.2,
        1.0
    )

    m = DistanceMatrix(i)

    p = build_plans(
        i,
        c,
        m,
        max_iterations=1,
        neighborhood_size=1,
        alns_iterations=1,
        verbose=False
    )

    assert p["A"]["objective"]["z_fail_expected"] > 0

    assert p["B"]["objective"]["z_fail_expected"] == 0

    assert c.data == original

    for k in p:

        rows = run_trials(
            i,
            c,
            m,
            p[k]["solution"],
            trials=5,
            seed=7
        )

        assert all(r["success"] for r in rows)

        print(
            k,
            p[k]["objective"]["z_total"],
            p[k]["objective"]["z_fail_expected"],
            [r["failed"] for r in rows]
        )

    print("PAIRED PLANNING TEST PASSED")


if __name__ == "__main__":

    import sys

    test_stochastic_planning(sys.argv[1])