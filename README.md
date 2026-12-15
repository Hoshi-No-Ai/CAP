# CAP: Continuously Adaptive Perception-Blind Humanoid Locomotion via Learned Denoising

[![Project Page](https://img.shields.io/badge/Project-Page-brightgreen.svg)](https://hoshi-no-ai.github.io/CAP/)
[![arXiv](https://img.shields.io/badge/arXiv-2609.11553-b31b1b.svg)](https://arxiv.org/abs/2609.11553)
[![CoRL 2026](https://img.shields.io/badge/CoRL-2026-blue.svg)](https://arxiv.org/abs/2609.11553)
[![Video](https://img.shields.io/badge/Video-YouTube-red.svg)](https://youtu.be/GE_GassSkYM)
[![CAP License](https://img.shields.io/badge/CAP_License-BSD--3--Clause-blue.svg)](LICENSE)

Official implementation of **CAP**, accepted at the **Conference on Robot Learning (CoRL) 2026**.

Hongjin Chen<sup>1,2</sup>, Zijun Xu<sup>1,3</sup>, Shihao Ma<sup>1</sup>, Yi Zhao<sup>1</sup>, Xilai Liu<sup>4</sup>, Ke Ma<sup>1,2</sup>, Wei Zhang<sup>4</sup>, Chunyang Xie<sup>4</sup>, Pengfei Li<sup>2</sup>, Jieru Zhao<sup>5</sup>, Wenchao Ding<sup>1,2,*</sup>

<sup>1</sup> Fudan University &nbsp; <sup>2</sup> TARS Robotics &nbsp; <sup>3</sup> Shanghai Innovation Institute<br>
<sup>4</sup> Harbin Institute of Technology &nbsp; <sup>5</sup> Shanghai Jiao Tong University<br>
<sup>*</sup> Corresponding author

[Project Page](https://hoshi-no-ai.github.io/CAP/) &nbsp;|&nbsp; [Paper](https://arxiv.org/abs/2609.11553) &nbsp;|&nbsp; [Video](https://youtu.be/GE_GassSkYM) &nbsp;|&nbsp; [Installation](docs/installation.md)

<p align="center">
  <a href="https://youtu.be/GE_GassSkYM">
    <img src="assets/teaser.webp" alt="CAP on the Unitree G1: camera cover and recovery, partial occlusion, and outdoor locomotion" width="95%"/>
  </a>
</p>

## Overview

CAP trains a single humanoid locomotion policy to use depth when it is informative and adapt as perception degrades or recovers. A learned denoising world model recovers terrain structure from corrupted depth, while a co-active proprioceptive VAE supplies body-state information from observation history. Both pathways feed a shared-gate mixture-of-experts actor-critic.

The method combines:

- **A denoising perceptive encoder.** A recurrent world model reconstructs clean, rotation-stabilized depth from corrupted observations.
- **A proprioceptive VAE.** Observation history provides depth-free state features alongside the perceptive pathway.
- **Coupled degradation training.** A depth-noise curriculum corrupts the world-model input; feature dropout exposes the policy to absent, corrupted and misaligned perceptive latents.
- **A shared-gate MoE policy.** The actor and critic share the gate and use separate experts.

CAP is trained in **Isaac Gym** and demonstrated on the **Unitree G1** under camera occlusion, sensor corruption and outdoor depth artifacts. See the [project page](https://hoshi-no-ai.github.io/CAP/) for experiments and limitations.

## Framework

<p align="center">
  <img src="assets/framework.png" alt="CAP architecture, clean-depth reconstruction objective and coupled degradation training" width="100%"/>
</p>

The policy runs at **50 Hz**. The camera and world model update at **10 Hz**, with the most recent perceptive feature held between visual updates.

## Installation

Follow the [installation guide](docs/installation.md) to set up the Conda environment, CUDA toolkit, Isaac Gym and local packages.

## Usage

Run the following commands from the repository root with the `cap` environment activated.

### Training

Train CAP on the Unitree G1. The released trainer uses Muon for selected
hidden-layer weights and Adam for the remaining parameters.

```bash
python legged_gym/legged_gym/scripts/train.py --task=g1_cap --headless \
    --num_envs=4096 --max_iterations=25000 --seed=42 --run_name=cap_train
```

Logs and checkpoints are saved under `legged_gym/logs/cap_g1/`.

### Unitree Go2W simulation

The [Go2W task](docs/training.md#unitree-go2w) uses 12 leg position targets
and four wheel velocity targets. Train and play it with the same CAP scripts.

```bash
python legged_gym/legged_gym/scripts/train.py --task=go2w_cap --headless \
    --num_envs=4096 --max_iterations=20000 --seed=1 --run_name=cap_go2w
python legged_gym/legged_gym/scripts/play.py --task=go2w_cap --load_run=-1 --checkpoint=-1
```

Use a Go2W checkpoint from `legged_gym/logs/cap_go2w/`. G1 checkpoints
have different input and output dimensions.

### Nominal depth-noise training

For controlled comparisons, use only the nominal depth-noise profile.
The noise curriculum and world-model feature dropout still apply.

```bash
python legged_gym/legged_gym/scripts/train.py --task=g1_cap_nominal --headless \
    --num_envs=4096 --max_iterations=25000 --seed=42 --run_name=cap_train_nominal
```

Logs and checkpoints are saved under `legged_gym/logs/cap_g1_nominal/`.

### Distributed training

Train one policy across four GPUs:

```bash
torchrun --standalone --nproc_per_node=4 legged_gym/legged_gym/scripts/train.py \
    --task=g1_cap --distributed --headless --num_envs=4096 \
    --max_iterations=25000 --seed=42 --run_name=cap_train_4gpu
```

`--num_envs` is the number of environments per GPU process: this configuration uses **16384 environments in total**. Policy, VAE and world-model parameters are synchronized across the four ranks.

### Playback

After training, visualize the latest run and checkpoint. Pretrained weights are not included.

```bash
python legged_gym/legged_gym/scripts/play.py --task=g1_cap --load_run=-1 --checkpoint=-1
```

Playback opens the simulator viewer and requires a graphics-capable session.

See the [training guide](docs/training.md) for additional configuration and usage options.

## Code Structure

```text
CAP/
├── assets/                  # Paper teaser and framework figure
├── legged_gym/
│   ├── legged_gym/
│   │   ├── envs/            # G1 and Go2W tasks, dynamics and depth corruption
│   │   ├── scripts/         # Training, playback and model export
│   │   └── utils/           # Terrain generation, configuration and export helpers
│   └── resources/           # G1 and Go2W robot descriptions
├── rsl_rl/rsl_rl/
│   ├── modules/             # CAP actor-critic and proprioceptive VAE
│   ├── algorithms/          # PPO and VAE updates
│   ├── runners/             # Rollouts, world-model learning and feature dropout
│   └── storage/             # CAP rollout storage
├── dreamer/dreamer/         # Perceptive world model, RSSM and configuration
├── raytracing/              # CUDA depth renderer
├── tests/                  # Policy, optimizer, world-model and export tests
└── docs/                   # Installation, training and deployment notes
```

The main task configuration is [g1_cap_config.py](legged_gym/legged_gym/envs/g1/g1_cap_config.py); world-model settings are in [configs.yaml](dreamer/dreamer/configs.yaml).

## Deployment

TODO: organize and release the real-robot deployment code.

## Citation

If you use CAP in your research, please cite:

```bibtex
@inproceedings{chen2026cap,
  title = {{CAP}: Continuously Adaptive Perception-Blind Humanoid Locomotion via Learned Denoising},
  author = {Chen, Hongjin and Xu, Zijun and Ma, Shihao and Zhao, Yi and Liu, Xilai and Ma, Ke and Zhang, Wei and Xie, Chunyang and Li, Pengfei and Zhao, Jieru and Ding, Wenchao},
  booktitle = {Conference on Robot Learning},
  year = {2026},
  eprint = {2609.11553},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2609.11553}
}
```

## License

CAP's original contributions are licensed under [BSD-3-Clause](LICENSE). Bundled upstream and upstream-derived code retains its own terms, including the HIMLoco and NVIDIA components. See [NOTICE](NOTICE) and the component license files for details.

## Acknowledgements

Our implementation builds on the following open-source projects. We thank their authors and maintainers for sharing the code and tools that support this work:

- [legged_gym](https://github.com/leggedrobotics/legged_gym) for the Isaac Gym environment infrastructure for legged locomotion.
- [rsl_rl](https://github.com/leggedrobotics/rsl_rl) for the PPO implementation and on-policy training framework.
- [HIMLoco](https://github.com/OpenRobotLab/HIMLoco) for the humanoid locomotion codebase that served as the starting point for our environment and training pipeline.
- [WMP-Loco](https://github.com/bytedance/WMP) for the world-model-based perception implementation for visual legged locomotion.
- [dreamerv3-torch](https://github.com/NM512/dreamerv3-torch) for the PyTorch Dreamer implementation underlying our perceptive world model.
- [raytracing](https://github.com/ashawkey/raytracing) for the CUDA ray tracer used to render depth observations in simulation.
