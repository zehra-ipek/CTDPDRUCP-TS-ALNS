import json
from pathlib import Path


class Config:

    def __init__(self, file_path):
        self.file_path = Path(file_path)

        with open(self.file_path, "r") as file:
            self.data = json.load(file)

    @staticmethod
    def ts_parameters(n):
        if n < 1:
            raise ValueError("Customer count must be positive")
        i, c, a, k = ((60, 20, 100, 8) if n <= 20 else
                      (90, 25, 200, 12) if n <= 100 else
                      (120, 30, 400, 15))
        return dict(max_iterations=i, neighborhood_size=c,
                    alns_iterations=a, early_stopping=(3*i+9)//10,
                    tenure_min=min(30, max(3, 15*n//100)),
                    tenure_max=min(35, max(6, 30*n//100)),
                    kick_threshold=k, max_kicks=2,
                    kick_ratio_min=0.20, kick_ratio_max=0.25,
                    cross_frequency=10)

    def get(self, section, parameter):
        return self.data[section][parameter]


if __name__ == "__main__":

    ROOT = Path(__file__).resolve().parent.parent

    config_path = (
        ROOT
        / "DATA"
        / "Parameter Settings"
        / "S_N100"
        / "config_used.json"
    )

    config = Config(config_path)

    print("Truck capacity:",
          config.get("vehicle", "truck_capacity"))

    print("Drone capacity:",
          config.get("vehicle", "drone_capacity"))

    print("Battery capacity:",
          config.get("energy", "drone_battery_capacity"))

    print("ALNS iterations:",
          config.get("alns", "iterations"))

    print("Monte Carlo trials:",
          config.get("monte_carlo", "trial_count"))