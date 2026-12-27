# PyNetSim: Wireless Sensor Network Simulator

[![License: GPL v3](https://img.shields.io/badge/license-GPLv3-blue.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FJIOT.2025.3552126-blue)](https://doi.org/10.1109/JIOT.2025.3552126)
[![Models on Zenodo](https://img.shields.io/badge/models-Zenodo%2013253417-blue)](https://zenodo.org/records/13253417)

Reference implementation for the paper *LEACH-RLC: Enhancing IoT Data Transmission With Optimized Clustering and Reinforcement Learning* (IEEE Internet of Things Journal, 2025). The scripts in [`tutorials/experiments`](tutorials/experiments) reproduce the results in the paper.

PyNetSim stands out as a network simulator specifically crafted for the evaluation of LEACH-based protocols, including traditional LEACH and its variants like LEACH-C. Developed in Python, this tool provides a versatile and accessible platform for researchers and students to test, analyze, and refine their clustering algorithms in the context of wireless sensor networks.

Key Features:

- LEACH-Based Protocol Testing: PyNetSim is purpose-built for assessing LEACH, LEACH-C, and other related protocols, enabling users to conduct comprehensive evaluations and comparisons.
- Python-Powered: Leveraging the simplicity and versatility of Python, PyNetSim offers an environment conducive to seamless experimentation and adaptation. Researchers and students can easily integrate and modify components to tailor simulations to their specific needs.

Whether you are a researcher aiming to optimize LEACH-based protocols or an educator guiding students through the complexities of wireless sensor networks, PyNetSim provides a reliable and efficient platform for your exploration and experimentation needs.

## Installation

PyNetSim needs Python 3.10 or newer. It is not published on PyPI; install it from this repository:

```bash
pip install git+https://github.com/fdojurado/PyNetSim
```

or, to run the experiments and tutorials, clone it and install it in editable mode:

```bash
git clone https://github.com/fdojurado/PyNetSim
cd PyNetSim
pip install -e .
```

## Usage

To use PyNetSim, you can follow the example below:

### Create a Configuration File

Create a configuration file in YAML format with the following structure:

```yaml
name: example network
seed: 1234
# Set the save path for the results
save_path: ./results/leach/
network:
  plot: False
  num_sensor: 100
  transmission_range: 60
  model: extended
  protocol:
    name: LEACH
    init_energy: 0.5
    rounds: 8000
  width: 100
  height: 100
  num_sink: 1
```

### Run the Simulation

```python
from pynetsim import PyNetSim

# Set the path to the configuration file
config_file = "config.yaml"

# Create a PyNetSim instance
pynetsim = PyNetSim(config_file)

# Run the simulation
pynetsim.run()
```

A new folder will be created with the results of the simulation.

To plot the results, you can use the following code:

```bash
python plot_results.py -i /path/to/results/ -o /path/to/output/
```

<!-- Section that explain how to run the experiments in the paper -->
## Experiments in the Paper

To reproduce the experiments in the paper, refer to the folder [experiments](tutorials/experiments). The folder contains the configuration files used in the experiments, as well as the scripts to run the simulations.

### Running LEACH

For example, to run five simulations of LEACH using the paper topology, you can use the following command:

```bash

python mult_sim_seed.py -c ./experiments/leach.yml -n leach -r 5

```

### Running LEACH-C

To run five simulations of LEACH-C using the paper topology, you can use the following command:

```bash
python mult_sim_seed.py -c ./experiments/leach-c.yml -n leach-c -r 5
```

### Running LEACH-RLC

Before running LEACH-RLC, you need to download the trained model from the following link: [Models](https://zenodo.org/records/13253417/files/models.zip?download=1&preview=1).

This is the agent released with the paper. The [corrected agent](#running-the-corrected-leach-rlc-agent) is in [`tutorials/rl/trained_model`](tutorials/rl/trained_model), and you do not need to download it.

Now, you need to extract the models.zip file and replace in the [LEACH-RLC yaml](tutorials/experiments/leach-rlc.yml) file the following fields:

```yaml
# Path to the cluster head model
cluster_head_model: /path/to/cluster_heads/ch_model.pt
# Cluster head path to the data, useful for mean and std
cluster_head_data: /path/to/cluster_heads/data/data.csv
# Path to the cluster assignment model
cluster_assignment_model: /path/to/cluster_assignment/cluster_assignment_model.pt
# Cluster assignment path to the data, useful for mean and std
cluster_assignment_data: /path/to/cluster_assignment/data/data.csv
```


To run five simulations of LEACH-RLC using the paper topology, you can run the below command within the tutorials folder:

```bash
python rl/mult_sim_seed.py -c ./experiments/leach-rlc.yml -n leach-rlc -m /path/to/rl-agent/rl_model.zip -l dqn_leach_add_log/ -r 5
```

### Running the corrected LEACH-RLC agent

This repository also has a corrected version of the LEACH-RLC agent. It is not the agent of the paper, and its results are different from the ones in the paper. The scripts above keep the original setup.

What changes:

- **Reward.** In the paper, a round with new clusters gets 0.1 more than a round that keeps them (Eq. 8), so the agent learns to generate new clusters in almost every round. The corrected reward has no bonus. It charges the energy that the network spends in the round, control packets included, and a penalty that grows when the node with the lowest battery falls behind the average.
- **State.** Nine values that summarise the network, instead of one value per node. They do not depend on the node IDs, so the agent can be used in networks that it has not seen.
- **Discount factor.** 0.95 instead of 0.90.
- **Evaluation.** The agent always takes the action with the highest value (`deterministic=True`).

The trained agent is in [`tutorials/rl/trained_model`](tutorials/rl/trained_model). To evaluate it with the MILP, run this in the tutorials folder:

```bash
python rl/evaluate_rlc.py
```

This needs the [GLPK](https://www.gnu.org/software/glpk/) solver. If you do not have it, you can use HiGHS:

```bash
pip install highspy
python rl/evaluate_rlc.py -s appsi_highs
```

To train it again, and to score it in ten random networks that are not used in the training:

```bash
python rl/train_rlc.py
```

The training uses a fast simulator with the same energy model, where a swap search replaces the MILP. These are the averages in the ten test networks:

| New clusters | First dead node (round) | Half of the nodes dead (round) | Control packets (Mbit) |
|---|---|---|---|
| Corrected agent | 993 | 1010 | 13.0 |
| Every round | 931 | 947 | 37.2 |
| Every 2 rounds | 959 | 995 | 19.5 |

In the network of `leach-rlc.yml`, evaluated in PyNetSim with the MILP (HiGHS), the first node dies in round 1016, and half of the nodes are dead in round 1035.

Not every training ends in a good agent, so the script trains five and keeps the best one in ten validation networks. All of this is for networks of 100 nodes, base station included, with the parameters of the paper. We do not claim that this agent is optimal.

### Running EE-LEACH

To run five simulations of EE-LEACH using the paper topology, you can use the following command:

```bash
python mult_sim_seed.py -c ./experiments/ee-leach.yml -n ee-leach -r 5
```

### Running LEACH-D

To run five simulations of LEACH-D using the paper topology, you can use the following command:

```bash
python mult_sim_seed.py -c ./experiments/leach-d.yml -n leach-d -r 5
```

### Running LEACH-CM

To run five simulations of LEACH-CM using the paper topology, you can use the following command:

```bash
python mult_sim_seed.py -c ./experiments/leach-cm.yml -n leach-cm -r 5
```


### Plotting the Results

We now have the results of the simulations in individual folders. To plot the results, you can use the following command:

```bash
python plot_results.py -i /path/to/results/leach /path/to/results/leach-c -o /path/to/output/
```


## License

This project is licensed under the GNU General Public License v3.0. See the [LICENSE](LICENSE) file for details.

## Citation

If you use PyNetSim in your research, please cite the following paper:

```bibtex
@article{jurado2025leachrlc,
  author  = {Jurado-Lasso, F. Fernando and Jurado, Jesus Fabian and Fafoutis, Xenofon},
  title   = {{LEACH-RLC}: Enhancing {IoT} Data Transmission With Optimized Clustering and Reinforcement Learning},
  journal = {IEEE Internet of Things Journal},
  year    = {2025},
  volume  = {12},
  number  = {13},
  pages   = {23462--23478},
  doi     = {10.1109/JIOT.2025.3552126}
}
```
