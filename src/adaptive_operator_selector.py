import random


class AdaptiveOperatorSelector:

    def __init__(
        self,
        seed=0,
        reaction_factor=0.2,
        min_weight=0.1
    ):

        self.rng = random.Random(seed)

        self.reaction_factor = reaction_factor
        self.min_weight = min_weight

        self.operator_pairs = [
            (destroy, repair)
            for destroy in ["D1", "D2", "D3", "D4"]
            for repair in ["R1", "R2", "R3"]
        ]

        self.weights = {
            pair: 1.0
            for pair in self.operator_pairs
        }

        self.usage = {
            pair: 0
            for pair in self.operator_pairs
        }

        self.rewards = {
            pair: 0.0
            for pair in self.operator_pairs
        }

    def select(self):

        pair = self.rng.choices(
            self.operator_pairs,
            weights=[
                self.weights[pair]
                for pair in self.operator_pairs
            ],
            k=1
        )[0]

        self.usage[pair] += 1

        return pair

    def update(self, destroy, repair, reward):

        pair = (destroy, repair)

        old_weight = self.weights[pair]

        new_weight = (
            (1 - self.reaction_factor) * old_weight
            + self.reaction_factor * reward
        )

        self.weights[pair] = max(
            self.min_weight,
            new_weight
        )

        self.rewards[pair] += reward

    def get_statistics(self):

        total_weight = sum(self.weights.values())

        return {
            f"{destroy}/{repair}": {
                "weight": self.weights[(destroy, repair)],
                "probability": (
                    self.weights[(destroy, repair)]
                    / total_weight
                ),
                "usage": self.usage[(destroy, repair)],
                "total_reward": self.rewards[(destroy, repair)]
            }
            for destroy, repair in self.operator_pairs
        }