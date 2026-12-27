#     PyNetSim: A Python-based Network Simulator for Low-Energy Adaptive Clustering Hierarchy (LEACH) Protocol
#     Copyright (C) 2024  F. Fernando Jurado-Lasso (ffjla@dtu.dk)

#     This program is free software: you can redistribute it and/or modify
#     it under the terms of the GNU General Public License as published by
#     the Free Software Foundation, either version 3 of the License, or
#     (at your option) any later version.

#     This program is distributed in the hope that it will be useful,
#     but WITHOUT ANY WARRANTY; without even the implied warranty of
#     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#     GNU General Public License for more details.

#     You should have received a copy of the GNU General Public License
#     along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""
Train the corrected LEACH-RLC agent.

Some trainings end in a poor agent, so this script trains one agent per seed and
keeps the one with the latest first dead node in the validation networks. The
final numbers come from test networks that are not used to train or to choose it.
"""

import argparse
import os
from multiprocessing import Pool

import numpy as np
import torch
from stable_baselines3 import DQN

from pynetsim.leach.rl.fast_env import FastEnv, FastNetwork, play, random_positions

SELF_PATH = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(SELF_PATH, "trained_model", "leach_rlc.zip")
TRAINING, VALIDATION, TEST = range(100, 120), range(200, 210), range(300, 310)


def networks(ids):
    return [FastNetwork(random_positions(i), seed=i) for i in ids]


def agent_policy(model):
    # deterministic=True: always the action with the highest value
    return lambda network: model.predict(network.observe(), deterministic=True)[0]


def score(policy, ids):
    runs = [play(network, policy) for network in networks(ids)]
    return {key: float(np.mean([run[key] for run in runs])) for key in runs[0]}


def train(job):
    seed, steps, folder = job
    torch.set_num_threads(1)
    model = DQN("MlpPolicy", FastEnv(networks(TRAINING), seed=seed), learning_rate=5e-4,
                learning_starts=512, batch_size=128, gamma=0.95, target_update_interval=500,
                exploration_fraction=0.5, exploration_final_eps=0.05, buffer_size=100_000,
                seed=seed)
    model.learn(steps)
    path = os.path.join(folder, f"seed_{seed}.zip")
    # The schedules are rebuilt on load, and saving them stores local paths
    model.save(path, exclude=["lr_schedule", "exploration_schedule"])
    return seed, path, score(agent_policy(model), VALIDATION)


def show(name, result):
    print(f"{name:22s} first dead {result['first_dead']:6.0f}   half dead {result['half_dead']:6.0f}   "
          f"new clusters {result['new_clusters']:4.0%}   control {result['control_mbits']:5.1f} Mbit", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--jobs", type=int, default=3, help="Trainings at the same time")
    parser.add_argument("--save", default="./rlc_agents", help="Folder for the trained agents")
    parser.add_argument("--test-only", metavar="MODEL", nargs="?", const=DEFAULT_MODEL,
                        help="Do not train, only score this agent in the test networks")
    args = parser.parse_args()
    if args.test_only:
        best = args.test_only
    else:
        os.makedirs(args.save, exist_ok=True)
        print("Validation networks")
        results = []
        with Pool(args.jobs) as pool:
            for result in pool.imap(train, [(s, args.steps, args.save) for s in args.seeds]):
                show(f"seed {result[0]}", result[2])
                results.append(result)
        best = max(results, key=lambda r: r[2]["first_dead"])[1]
        print("Best agent:", best)
    print("Test networks")
    show("agent", score(agent_policy(DQN.load(best)), TEST))
    show("every round", score(lambda network: 1, TEST))
    show("every 2 rounds", score(lambda network: network.rounds_since >= 2, TEST))


if __name__ == "__main__":
    main()
