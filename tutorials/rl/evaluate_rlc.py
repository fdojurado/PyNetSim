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

"""Evaluate the corrected LEACH-RLC agent in PyNetSim, with the MILP."""

import argparse
import os

from stable_baselines3 import DQN

from pynetsim.config import NETWORK_MODELS, load_config
from pynetsim.leach.rl.leach_rlc import LEACH_RLC
from pynetsim.network.network import Network

SELF_PATH = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", default=os.path.join(
        SELF_PATH, "..", "experiments", "leach-rlc.yml"))
    parser.add_argument("-m", "--model", default=os.path.join(
        SELF_PATH, "trained_model", "leach_rlc.zip"))
    parser.add_argument("-n", "--name", default="leach-rlc-corrected")
    parser.add_argument("-s", "--solver", default="glpk",
                        help="Pyomo solver, for example glpk or appsi_highs")
    parser.add_argument("--rounds", type=int, help="Stop after this number of rounds")
    args = parser.parse_args()

    config = load_config(args.config)
    network = Network(config=config)
    net_model = NETWORK_MODELS[config.network.model](config=config, network=network)
    network.set_model(net_model)
    network.initialize()
    net_model.init()
    env = LEACH_RLC(network, net_model, config, solver=args.solver, test=True)
    model = DQN.load(args.model)

    obs, _ = env.reset()
    nodes = env.episode_network.alive_nodes()
    done, new, first_dead, half_dead = False, 1, None, None
    limit = args.rounds or config.network.protocol.rounds
    while not done and env.round_number < limit:
        action = int(model.predict(obs, deterministic=True)[0])
        new += action
        obs, _, done, _, _ = env.step(action)
        alive = env.episode_network.alive_nodes()
        if first_dead is None and alive < nodes:
            first_dead = env.round_number
        if half_dead is None and alive <= (nodes + 1) // 2:
            half_dead = env.round_number
        if env.round_number % 100 == 0:
            print(f"Round {env.round_number}: {alive} nodes alive", flush=True)
    print(f"First dead node: round {first_dead}. Half of the nodes dead: round {half_dead}. "
          f"New clusters in {new / env.round_number:.0%} of the {env.round_number} rounds.")
    env.episode_network.set_stats_name(args.name)
    env.episode_network.export_stats()


if __name__ == "__main__":
    main()
