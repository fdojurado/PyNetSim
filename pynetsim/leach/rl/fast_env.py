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
Fast environment to train the corrected LEACH-RLC agent.

It has the same energy model as the extended model of PyNetSim, but it works on
arrays, and it replaces the MILP with a swap search over the same objective.
The search does not always return the optimum. Use it for training, and
pynetsim.leach.rl.leach_rlc.LEACH_RLC, with the MILP, for the evaluation.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from pynetsim.config import (DEFAULT_EAMP, DEFAULT_EDA, DEFAULT_EELECT, DEFAULT_EFS,
                             DEFAULT_CLUSTER_HEAD_PERCENTAGE, DEFAULT_INIT_ENERGY,
                             DEFAULT_PACKET_SIZE)
from pynetsim.leach.rl.leach_rlc import N_OBS, observe, reward

ALPHA, BETA = 54.82876630831832, 14.53707859358856
CONTROL_ENERGY = DEFAULT_EELECT * 1000
CONTROL_BITS = 400  # per node, as counted by the extended model
RX = DEFAULT_EELECT * DEFAULT_PACKET_SIZE


def random_positions(seed, num_nodes=99, side=100):
    """Positions of a random network."""
    return np.random.default_rng(1000 + seed).integers(0, side + 1, (num_nodes, 2)).astype(float)


def amplifier(distance):
    threshold = (DEFAULT_EFS / DEFAULT_EAMP)**0.5
    return DEFAULT_PACKET_SIZE * np.where(distance <= threshold, DEFAULT_EFS * distance**2,
                                          DEFAULT_EAMP * distance**4)


def swap_search(member_cost, head_cost, k, starts):
    """Choose k heads: swap one head at a time while the objective improves."""
    best_cost, best = np.inf, None
    for heads in starts:
        heads = list(heads)
        cost = head_cost[heads].sum() + member_cost[:, heads].min(axis=1).sum()
        while True:
            ordered = np.sort(member_cost[:, heads], axis=1)
            nearest = np.argmin(member_cost[:, heads], axis=1)
            move = None
            for i in range(k):
                second = ordered[:, 1] if k > 1 else np.inf
                without = np.where(nearest == i, second, ordered[:, 0])
                costs = (head_cost[heads].sum() - head_cost[heads[i]] + head_cost
                         + np.minimum(without[:, None], member_cost).sum(axis=0))
                costs[heads] = np.inf
                j = int(np.argmin(costs))
                if costs[j] < cost - 1e-12:
                    cost, move = costs[j], (i, j)
            if move is None:
                break
            heads[move[0]] = move[1]
        if cost < best_cost:
            best_cost, best = cost, heads
    return best


class FastNetwork:
    def __init__(self, positions, sink=(50, 175), init_energy=DEFAULT_INIT_ENERGY, seed=0):
        self.n, self.init_energy = len(positions), init_energy
        between = np.linalg.norm(positions[:, None] - positions[None], axis=2)
        self.to_node = RX + amplifier(between)
        self.to_sink = ((DEFAULT_EELECT + DEFAULT_EDA) * DEFAULT_PACKET_SIZE
                        + amplifier(np.linalg.norm(positions - np.array(sink), axis=1)))
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.energy = np.full(self.n, float(self.init_energy))
        self.previous_heads = set()
        self.round = self.control_bits = 0
        self.first_dead = self.half_dead = None
        self.new_clusters()
        self.run_round()

    def new_clusters(self):
        alive = np.flatnonzero(self.energy > 0)
        candidates = alive[self.energy[alive] >= self.energy[alive].mean()]
        k = int(np.ceil(len(alive) * DEFAULT_CLUSTER_HEAD_PERCENTAGE))
        if len(candidates) <= k:
            heads = candidates
        else:
            member_cost = ALPHA * self.to_node[np.ix_(alive, candidates)]
            head_cost = BETA * self.to_sink[candidates]
            starts = [np.argsort(head_cost + member_cost.sum(axis=0) / k)[:k]]
            starts += [self.rng.choice(len(candidates), k, replace=False) for _ in range(5)]
            heads = np.sort(candidates[swap_search(member_cost, head_cost, k, starts)])
        self.set_clusters(heads)

    def set_clusters(self, heads):
        self.heads = np.array(heads)
        self.assigned = self.heads[np.argmin(self.to_node[:, self.heads], axis=1)]
        self.rounds_since = 0
        self.energy_at_election = self.energy.copy()

    def run_round(self):
        """Same order as the extended model: members, heads, control packets."""
        self.round += 1
        self.rounds_since += 1
        energy = self.energy
        is_head = np.zeros(self.n, bool)
        is_head[self.heads] = True
        senders = (energy > 0) & ~is_head
        cost = np.where(is_head, self.to_sink, self.to_node[np.arange(self.n), self.assigned])
        cost += np.where(is_head, RX * np.bincount(self.assigned[senders], minlength=self.n), 0)
        if (energy > cost).all():
            energy -= cost
        else:  # a node dies in this round, or it is already dead: go one by one
            for i in np.flatnonzero(senders):
                head = self.assigned[i]
                energy[i] -= self.to_node[i, head]
                if energy[head] > 0:
                    energy[head] -= RX
            for head in self.heads:
                if energy[head] > 0:
                    energy[head] -= self.to_sink[head]
        heads = set(self.heads.tolist())
        if heads - self.previous_heads:
            alive = energy > 0
            energy[alive] -= CONTROL_ENERGY
            self.control_bits += CONTROL_BITS * int(alive.sum())
        self.previous_heads = heads
        alive = int((energy > 0).sum())
        if self.first_dead is None and alive < self.n:
            self.first_dead = self.round
        if self.half_dead is None and alive <= (self.n + 1) // 2:
            self.half_dead = self.round
        return alive

    def step(self, new):
        if new:
            self.new_clusters()
        return self.run_round()

    def observe(self):
        alive = self.energy > 0
        members = np.bincount(self.assigned[alive], minlength=self.n)[self.heads] - 1
        cost = members * RX + self.to_sink[self.heads] + CONTROL_ENERGY
        return observe(self.energy, self.init_energy, self.heads,
                       self.energy_at_election, cost, self.rounds_since)


class FastEnv(gym.Env):
    """An episode is one network, chosen at random, until its first dead node."""

    def __init__(self, networks, seed=0):
        super().__init__()
        self.networks = networks
        self.rng = np.random.default_rng(seed)
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(-5, 5, (N_OBS,), np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.network = self.networks[self.rng.integers(len(self.networks))]
        self.network.reset()
        return self.network.observe(), {}

    def step(self, action):
        before = self.network.energy.copy()
        alive = self.network.step(int(action))
        return (self.network.observe(), reward(before, self.network.energy, self.network.init_energy),
                alive < self.network.n, False, {})


def play(network, policy, max_rounds=3000):
    """Run a network until half of its nodes are dead. The policy gets the network."""
    network.reset()
    new = 1
    while network.half_dead is None and network.round < max_rounds:
        action = int(policy(network))
        new += action
        network.step(action)
    return {"first_dead": network.first_dead, "half_dead": network.half_dead,
            "new_clusters": new / network.round, "control_mbits": network.control_bits / 1e6}
