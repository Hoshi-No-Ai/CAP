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

## Unitree Go2W

Choose `--task=go2w_cap` for the wheeled quadruped in Isaac Gym. See
[the task configuration](../legged_gym/legged_gym/envs/go2w/go2w_cap_config.py)
for the controller, randomization, camera and reward settings.

- The 16 actions follow the simulator's joint order. Leg actions offset the
  default pose by 0.25 rad per unit. Wheel actions set angular velocity at
  10 rad/s per unit. Wheel joints are identified by name.
- The actor receives 57 values per step. Wheel angle slots are zero in both
  actor and critic observations, including terminal observations. The critic
  also receives base velocity, disturbance and 187 terrain heights for a total
  of 250 values. The action standard deviation is learned without a lower
  bound based on joint position limits.
- A virtual depth camera sits 0.31 m forward and 0.09 m above the base origin.
  Its downward pitch varies from 8 to 12 degrees. The stabilized target uses
  a nominal 10-degree pitch. Both views use CAP's cropped mesh renderer.
- The default 40-column curriculum assigns five columns each to upward and
  downward steps. Step height increases from 0.10 to 0.80 m and the gap
  opening from 0.15 to 0.90 m across the curriculum rows. These dimensions
  describe the generated terrain before mesh simplification.

The [Go2W URDF](../legged_gym/resources/robots/go2w_30_unitree/urdf/go2w.urdf)
uses collision primitives for visualization. No pretrained weights are included.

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
