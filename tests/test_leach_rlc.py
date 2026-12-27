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

import os

import numpy as np
import pytest
from stable_baselines3 import DQN

import pynetsim.leach.leach_milp.leach_ce_e as milp
from pynetsim.config import NETWORK_MODELS, load_config
from pynetsim.leach.rl.fast_env import FastEnv, FastNetwork, play, random_positions
from pynetsim.leach.rl.leach_rlc import LEACH_RLC, N_OBS, reward
from pynetsim.network.network import Network

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MODEL = os.path.join(ROOT, "tutorials", "rl", "trained_model", "leach_rlc.zip")
CONFIG = os.path.join(ROOT, "tutorials", "experiments", "leach-rlc.yml")


def test_same_seed_gives_the_same_run():
    runs = [play(FastNetwork(random_positions(1), seed=1), lambda n: n.rounds_since >= 3)
            for _ in range(2)]
    assert runs[0] == runs[1]


def test_reward_charges_energy_and_imbalance():
    before = np.full(4, 0.5)
    less, more = before - 0.0005, before - 0.001
    uneven = before - np.array([0.002, 0, 0, 0])
    assert reward(before, less, 0.5) > reward(before, more, 0.5)
    assert reward(before, less, 0.5) > reward(before, uneven, 0.5)


def test_state_does_not_depend_on_node_ids():
    positions = random_positions(2)
    order = np.random.default_rng(0).permutation(len(positions))
    a, b = FastNetwork(positions), FastNetwork(positions[order])
    heads = [3, 20, 41, 60, 77]
    for network, chosen in ((a, heads), (b, [int(np.flatnonzero(order == h)[0]) for h in heads])):
        network.energy[:] = network.init_energy
        network.previous_heads = set()
        network.set_clusters(chosen)
        network.run_round()
    assert np.allclose(a.observe(), b.observe())


def test_fast_network_matches_pynetsim(monkeypatch, tmp_path):
    """Same heads in both, so that the solver is not needed."""
    monkeypatch.chdir(tmp_path)
    config = load_config(CONFIG)
    network = Network(config=config)
    net_model = NETWORK_MODELS[config.network.model](config=config, network=network)
    network.set_model(net_model)
    network.initialize()
    net_model.init()
    fast = FastNetwork(np.array([[n.x, n.y] for n in network if n.node_id != 1], float))
    rng = np.random.default_rng(0)
    plan = [np.sort(rng.choice(99, 5, replace=False)) for _ in range(500)]
    chosen = iter(plan)

    def choose(_):
        heads = next(chosen)
        assigned = heads[np.argmin(fast.to_node[:, heads], axis=1)]
        return [int(h) + 2 for h in heads], {i + 2: int(h) + 2 for i, h in enumerate(assigned)}

    monkeypatch.setattr(milp.LEACH_CE_E, "choose_cluster_heads", choose)
    env = LEACH_RLC(network, net_model, config, test=True)
    obs, _ = env.reset()
    fast.energy[:] = fast.init_energy
    fast.previous_heads, used = set(), 1
    fast.set_clusters(plan[0])
    fast.run_round()
    for step in range(1000):
        assert np.allclose(env._energy(), fast.energy, atol=1e-9)
        if (fast.energy <= 0).any():
            break
        assert np.allclose(obs, fast.observe(), atol=1e-4)
        action = int(rng.random() < 0.4)
        if action:
            fast.set_clusters(plan[used])
            used += 1
        fast.run_round()
        obs, *_ = env.step(action)
    assert (fast.energy <= 0).any(), "the comparison should reach the first dead node"


def test_environment_has_the_expected_shape():
    env = FastEnv([FastNetwork(random_positions(3))])
    obs, _ = env.reset()
    assert obs.shape == (N_OBS,) and env.observation_space.contains(obs)


@pytest.mark.parametrize("seed", [400, 401, 402])
def test_trained_agent_beats_fixed_intervals(seed):
    """In networks that were not used to train or to choose the agent."""
    model = DQN.load(MODEL)
    network = FastNetwork(random_positions(seed), seed=seed)
    agent = play(network, lambda n: model.predict(n.observe(), deterministic=True)[0])
    for interval in (1, 2):
        fixed = play(network, lambda n: n.rounds_since >= interval)
        assert agent["first_dead"] > fixed["first_dead"]
        assert agent["control_mbits"] < fixed["control_mbits"]


def test_milp_assigns_every_node(monkeypatch, tmp_path):
    pytest.importorskip("highspy")
    monkeypatch.chdir(tmp_path)
    config = load_config(CONFIG)
    network = Network(config=config)
    net_model = NETWORK_MODELS[config.network.model](config=config, network=network)
    network.set_model(net_model)
    network.initialize()
    net_model.init()
    env = LEACH_RLC(network, net_model, config, solver="appsi_highs", test=True)
    env.reset()
    for step in range(120):
        env.step(step % 2)
        heads = {node.node_id for node in env.episode_network if node.is_cluster_head}
        assert len(heads) == 5
        assert all(node.cluster_id in heads for node in env._nodes())
