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
Corrected LEACH-RLC environment.

It keeps the idea of the paper: an agent decides, at every round, whether to
keep the current clusters or to generate new ones with the MILP. The reward and
the state are different from the ones in the paper (see the README):

- The reward charges the energy that the network spends in the round, control
  packets included, and a penalty that grows when the node with the lowest
  battery falls behind the average. There is no bonus for new clusters.
- The state summarises the network, and it does not depend on the node IDs, so
  the same agent can be used in networks that it has not seen.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

import pynetsim.leach.rl as rl
from pynetsim.leach.leach_milp.leach_ce_e import LEACH_CE_E

KEEP, NEW_CLUSTERS = 0, 1
N_OBS = 9
IMBALANCE_WEIGHT = 3.0


def observe(energy, init_energy, heads, energy_at_election, head_cost, rounds_since):
    """
    State of the agent.

    :param energy: remaining energy of every node (J)
    :param init_energy: initial energy of a node (J)
    :param heads: indices of the current cluster heads
    :param energy_at_election: energy of every node when the heads were chosen
    :param head_cost: energy that each head spends per round (J)
    :param rounds_since: rounds since the heads were chosen
    """
    average = energy[energy > 0].mean() if (energy > 0).any() else 0.0
    head_energy = energy[heads]
    start = np.maximum(energy_at_election[heads], 1e-4)
    spent = (energy_at_election[heads] - head_energy) / start
    scale = 0.1 * init_energy
    return np.array([
        average / init_energy,
        energy.min() / init_energy,
        (head_energy.min() - average) / scale,
        (head_energy.min() - energy.min()) / scale,
        spent.max(),
        spent.mean(),
        min((head_energy / head_cost).min() / 50, 1),
        min(rounds_since / 50, 1),
        head_cost.max() / (0.01 * init_energy),
    ], dtype=np.float32).clip(-5, 5)


def reward(before, after, init_energy):
    """Reward of a round, from the energy of every node before and after it."""
    before, after = before.clip(0), after.clip(0)
    average = after.mean()
    if average <= 0:
        return -5.0
    spent = (before.sum() - after.sum()) / (0.001 * init_energy * len(after))
    imbalance = (average - after.min()) / average
    return float(1 - spent - IMBALANCE_WEIGHT * imbalance**2)


class LEACH_RLC(gym.Env):
    """The environment on top of the PyNetSim network and the MILP."""

    def __init__(self, network, net_model, config, solver="glpk", test=False):
        super().__init__()
        self.name = "LEACH_RLC"
        self.network, self.net_model, self.config = network, net_model, config
        self.solver, self.test = solver, test
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(-5, 5, (N_OBS,), np.float32)

    def _nodes(self):
        return [node for node in self.episode_network if node.node_id != 1]

    def _energy(self):
        return np.array([node.remaining_energy for node in self._nodes()])

    def _obs(self):
        nodes, model = self._nodes(), self.episode_net_model
        heads = [i for i, node in enumerate(nodes) if node.is_cluster_head]
        cost = []
        for i in heads:
            members = sum(node.cluster_id == nodes[i].cluster_id and node.remaining_energy > 0
                          for node in nodes) - 1
            cost.append(members * model.calculate_energy_rx()
                        + model.calculate_energy_tx_ch(src=nodes[i].node_id)
                        + model.ctrl_pkt_energy)
        return observe(self._energy(), self.config.network.protocol.init_energy, heads,
                       self.energy_at_election, np.array(cost), self.rounds_since)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.episode_network, self.episode_net_model = rl.copy_network(
            network=self.network, net_model=self.net_model)
        self.milp = LEACH_CE_E(network=self.episode_network,
                               net_model=self.episode_net_model, solver=self.solver)
        for node in self.episode_network:
            node.is_cluster_head = False
            node.dst_to_sink = self.episode_network.distance_to_sink(node)
        self.energy_at_election = self._energy()
        self.round_number = self.milp.evaluate_round(round=0)
        self.rounds_since = 1
        return self._obs(), {}

    def step(self, action):
        before = self._energy()
        if int(action) == NEW_CLUSTERS:
            self.energy_at_election, self.rounds_since = before, 0
            self.round_number = self.milp.evaluate_round(round=self.round_number)
        else:
            self.round_number += 1
            self.episode_net_model.dissipate_energy(round=self.round_number)
        self.rounds_since += 1
        after = self._energy()
        alive = int((after > 0).sum())
        # Training stops at the first dead node, the evaluation at the last one
        done = alive == 0 if self.test else alive < len(after)
        return (self._obs(), reward(before, after, self.config.network.protocol.init_energy),
                done, False, {"network": self.episode_network,
                              "network_model": self.episode_net_model})
