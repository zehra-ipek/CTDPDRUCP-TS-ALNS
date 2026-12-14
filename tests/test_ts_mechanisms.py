import argparse
from copy import deepcopy
from config import Config
from data_loader import load_instance
from distance import DistanceMatrix
from ts_alns import TSALNS


def test(instance_path, config_path):
    instance = load_instance(instance_path)
    config = Config(config_path)
    ts = TSALNS(instance, config, DistanceMatrix(instance), seed=0)
    initial, _ = ts.initialize_solution()
    signature = ts.solution_signature(initial)
    ts.parameters.update(kick_threshold=1, max_kicks=2, cross_frequency=1)
    result = ts.run(initial_solution=initial, max_iterations=4, neighborhood_size=3,
                    alns_iterations=5, early_stopping=4, verbose=False,diversified_repair=True,adaptive_selection=False,hybrid_repair=False)
    stats = result['statistics']
    assert result['success'] and result['complete'] and result['feasible']
    assert ts.solution_signature(initial) == signature
    assert stats['initial_intensifications'] == 1
    assert 0 < stats['kick_attempts'] <= 2
    assert stats['successful_kicks'] <= stats['kick_attempts']
    assert all(b['best_cost'] <= a['best_cost'] + 1e-9 for a,b in zip(result['convergence_data'], result['convergence_data'][1:]))
    if len(initial.vehicle_pairs) > 1:
        assert stats['cross_attempts'] == result['iterations']
    print(stats)
    print('Kick trigger and global best protection passed')
    print('Successful kick:', stats['successful_kicks'] > 0)
    print('Elite intensification exercised:', stats['intensifications'] > 0)
    print('Multi-pair cross trigger exercised:', stats['cross_attempts'] > 0)
    for operator, stats in result["operator_statistics"].items():
        diagnostic_count = sum(
            result["statistics"]["neighborhood_by_operator"]
            .get(operator, {})
            .values()
        )

        assert stats["usage"] == diagnostic_count, (
            f"Operator usage mismatch: {operator}"
        )

    print("Adaptive operator consistency passed")
    print("\n--- Adaptive Operator Statistics ---")

    for operator, stats in result["operator_statistics"].items():
        print(
            f"{operator} | "
            f"Weight: {stats['weight']:.4f} | "
            f"Probability: {stats['probability']:.4f} | "
            f"Usage: {stats['usage']} | "
            f"Reward: {stats['total_reward']:.2f}"
        )
    print("\n--- Hybrid Repair Statistics ---")

    hybrid_stats = result["hybrid_statistics"]

    if hybrid_stats:
        print("\n--- Hybrid Repair Statistics ---")
        print("Greedy:", hybrid_stats["greedy"])
        print("Diversified:", hybrid_stats["diversified"])
    else:
        print("\nHybrid repair: Disabled")

    if result["parameters"]["hybrid_repair"]:

        print("\n--- Hybrid Repair Statistics ---")

        print("Greedy:", hybrid_stats["greedy"])
        print("Diversified:", hybrid_stats["diversified"])

        assert hybrid_stats["greedy"] > 0
        assert hybrid_stats["diversified"] > 0

    else:

        assert not hybrid_stats
        print("\nHybrid repair: Disabled")

    print("Hybrid repair mechanism passed!")

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--instance', required=True)
    p.add_argument('--config', required=True)
    a = p.parse_args()
    test(a.instance, a.config)
