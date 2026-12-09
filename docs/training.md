# Training and configuration

Train the Unitree G1 with the `g1_cap` task.

~~~bash
python legged_gym/legged_gym/scripts/train.py --task=g1_cap --headless --run_name=my_run
~~~

Configuration: legged_gym/legged_gym/envs/g1/g1_cap_config.py, its common
humanoid/robot parents, and dreamer/dreamer/configs.yaml.

The default configuration uses 4096 environments and 24 policy steps per
rollout. Set --num_envs to change the environment count and --max_iterations
to set the training duration.

## Paper terminology

| Paper term | Implementation |
| --- | --- |
| CAP policy / shared-gate MoE | CAPActorCritic in cap_actor_critic.py |
| Proprioceptive VAE encoder | ProprioceptiveVAE in proprioceptive_vae.py |
| Perceptive world-model encoder | WorldModel, MultiEncoder and RSSM in dreamer |
| PPO | CAPPPO in cap_ppo.py |
| Depth-noise curriculum / WM-feature dropout | environment noise generator / CAPOnPolicyRunner |
| Stabilized clean depth target | G1 target configuration and humanoid depth renderer |

The policy runs at 50 Hz. The camera/WM updates every five policy steps
(10 Hz), with actor-facing WM features held between updates.

## Distributed training

~~~bash
torchrun --standalone --nproc_per_node=4 legged_gym/legged_gym/scripts/train.py \
    --task=g1_cap --distributed --headless --num_envs=4096 \
    --max_iterations=25000 --seed=42 --run_name=cap_train_4gpu
~~~

num_envs is per process: this requests 16384 environments across four GPUs.
The runner synchronizes policy, VAE and world-model parameters.

## Optimizer

The released training configuration uses a hybrid Muon and Adam optimizer.
Muon updates selected hidden-layer weight matrices in PPO, the proprioceptive
VAE and the world model. Adam updates the remaining parameters.
