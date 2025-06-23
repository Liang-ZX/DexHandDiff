import wandb
import pdb
import json
import diffuser.sampling as sampling
import diffuser.utils as utils
import numpy as np
import os
from os.path import join
import copy
from tqdm import tqdm
from copy import deepcopy
import datetime
from diffuser.utils.arrays import to_torch, to_np, to_device
import torch
from scipy.spatial.transform import Rotation

# os.environ['CUDA_VISIBLE_DEVICES'] = '0'
device = 'cuda'

def quaternion_to_euler(q):
    # scipy [x,y,z,w]
    q_scipy = [q[1], q[2], q[3], q[0]]
    rot = Rotation.from_quat(q_scipy)
    euler = rot.as_euler('xyz', degrees=False)
    return euler


# -----------------------------------------------------------------------------#
# ----------------------------------- setup -----------------------------------#
# -----------------------------------------------------------------------------#

class Parser(utils.Parser):
    dataset: str = 'pen-expert-v1'
    config: str = 'config.adroit_pen'
    # dataset: str = 'block-expert-v1'
    # config: str = 'config.shadow_block'  # 'config.adroit_pen'


args = Parser().parse_args('plan')
timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
args.savepath = os.path.join(args.savepath, timestamp)
if not os.path.exists(args.savepath):
    os.makedirs(args.savepath)

wandb.init(
    project='diffusion-adroit-plan-guided',
    # dir=wandb_dir,
    name=args.exp_name + '-' + timestamp,
    config=args.__dict__,
)

# -----------------------------------------------------------------------------#
# ---------------------------------- loading ----------------------------------#
# -----------------------------------------------------------------------------#

def get_qpos(env):
    if 'block' in env.name:
        obs = env.unwrapped._get_obs()
    else:
        state = env.get_env_state()
        qpos = state['qpos']
        qvel = state['qvel']
        # door_body_pos = state['door_body_pos']
        obs = env.get_obs()

    ################################
    if 'pen' in env.name:
        q_dim = 30
        desired_pen = obs[q_dim+3:q_dim + 9]
        ret = np.concatenate([qpos, desired_pen], axis=-1)
    elif 'relocate' in env.name:
        pos_diff = obs[30:]
        ret = np.concatenate([qpos, pos_diff], axis=-1)
    elif 'door' in env.name:
        door_body_pos = state['door_body_pos']
        palm_pos = obs[29:32]
        handle_pos = obs[32:35]
        ret = np.concatenate([qpos, palm_pos, handle_pos], axis=-1)
        # ret = qpos
    elif 'hammer' in env.name:
        q_dim = 33
        other_obs = obs[q_dim:]  # palm_pos, obj_pos, obj_rot, target_pos, np.array([nail_impact]) [-1.0, 1.0]
        ret = np.concatenate([qpos, other_obs], axis=-1)
    elif 'block' in env.name:
        observation = obs['observation']
        desired_goal = obs['desired_goal']
        ret = np.concatenate([observation, desired_goal], axis=-1)
    else:
        ret = qpos
    return ret
    # return np.concatenate([qpos, door_body_pos], axis=-1)


# load diffusion model and value function from disk
diffusion_experiment = utils.load_diffusion(
    args.loadbase, args.dataset, args.diffusion_loadpath, args.timestamp,
    epoch=args.diffusion_epoch, seed=args.seed,
)
# value_experiment = utils.load_diffusion(
#     args.loadbase, args.dataset, args.value_loadpath,
#     epoch=args.value_epoch, seed=args.seed,
# )

# # ensure that the diffusion model and value function are compatible with each other
# utils.check_compatibility(diffusion_experiment, value_experiment)

diffusion = diffusion_experiment.ema
dataset = diffusion_experiment.dataset
renderer = diffusion_experiment.renderer
diffusion.eval()

# # initialize value guide
# value_function = value_experiment.ema
guide_config = utils.Config(args.guide, verbose=False)
guide = guide_config()

logger_config = utils.Config(
    utils.Logger,
    renderer=renderer,
    logpath=args.savepath,
    vis_freq=args.vis_freq,
    max_render=args.max_render,
)

# # policies are wrappers around an unconditional diffusion model and a value guide
policy_config = utils.Config(
    args.policy,
    guide=guide,
    scale=args.scale,
    diffusion_model=diffusion,
    normalizer=dataset.normalizer,
    preprocess_fns=args.preprocess_fns,
    ## sampling kwargs
    sample_fn=sampling.n_step_guided_p_sample,
    n_guide_steps=args.n_guide_steps,
    t_stopgrad=args.t_stopgrad,
    scale_grad_by_std=args.scale_grad_by_std,
    verbose=False,
    env=dataset.env,
)

logger = logger_config()
policy = policy_config()
policy.diffusion_model.to(device)

# -----------------------------------------------------------------------------#
# --------------------------------- main loop ---------------------------------#
# -----------------------------------------------------------------------------#

env = dataset.env

env.seed(args.random_seed)
np.random.seed(args.random_seed)

num_episodes = 3
rewards, scores = [], []
assert args.plan_horizon <= diffusion.horizon

# times = []
for _ in range(num_episodes):

    if 'maze' in env.name:
        assert args.custom_target is not None
        env.reset()
        observation = env.reset_to_location(location=(3.05539721, 1.93634308))
        env.set_target()
        print(f'Resetting target ### {args.custom_target.custom_target} ###')
        print("State:", env.state_vector())
        print("Target", env._target)
    elif 'door' in env.name:
        env.reset()
        sim = env.unwrapped.sim
        joint_name = 'door_hinge'
        joint_id = sim.model.joint_name2id(joint_name)
        sim.model.dof_damping[joint_id] = 1.0  # damping 1 Resistance in motion
        sim.model.dof_frictionloss[joint_id] = 2.0  # frictionloss 2 Resistance in static state

        # # TODO: close door
        # qs_cur = env.unwrapped.get_env_state()
        # qs_cur["qpos"][28] = np.pi / 4
        # qs_cur["qpos"][29] = np.pi / 2 * 0.9
        # qs_cur["qpos"][0] -= 0.35
        # env.unwrapped.set_env_state(qs_cur)

        # # TODO: open door 110 degree
        # sim.model.jnt_range[joint_id] = np.array([0., np.pi])
        #
        # ARTZ_name = "ARTz"
        # ARTZ_id = sim.model.joint_name2id(ARTZ_name)
        # sim.model.jnt_range[ARTZ_id] = np.array([-1., 1.5])
        #
        # ARTZ_actuator_name = "A_ARTz"
        # ARTZ_actuator_id = sim.model.actuator_name2id(ARTZ_actuator_name)
        # sim.model.actuator_ctrlrange[ARTZ_actuator_id] = np.array([-1., 1.5])
        #
        # ARRX_name = "ARRx"
        # ARRX_id = sim.model.joint_name2id(ARRX_name)
        # sim.model.jnt_range[ARRX_id] = np.array([-1.5, 1.5])
        #
        # ARRX_actuator_name = "A_ARRx"
        # ARRX_actuator_id = sim.model.actuator_name2id(ARRX_actuator_name)
        # sim.model.actuator_ctrlrange[ARRX_actuator_id] = np.array([-1.5, 1.5])
        #
        # ARRY_name = "ARRy"
        # ARRY_id = sim.model.joint_name2id(ARRY_name)
        # sim.model.jnt_range[ARRY_id] = np.array([-1.5, 1.5])
        #
        # ARRY_actuator_name = "A_ARRy"
        # ARRY_actuator_id = sim.model.actuator_name2id(ARRY_actuator_name)
        # sim.model.actuator_ctrlrange[ARRY_actuator_id] = np.array([-1.5, 1.5])
        # sim.forward()

        orig_state_dict = env.unwrapped.get_env_state()
        renderer.env.unwrapped.set_env_state(orig_state_dict)
        # observation = env.get_obs()
        observation = get_qpos(env)
    elif 'pen' in env.name:  # TODO
        env.reset()
        sim = env.unwrapped.sim

        # TODO pen
        desired_orien = np.zeros(3)
        desired_orien[0] = np.random.uniform(low=-1, high=1)
        desired_orien[1] = np.random.uniform(low=-0.5, high=0)  # if 1.57 then [1,0,0]
        target_obj_bid = sim.model.body_name2id("target")
        sim.model.body_quat[target_obj_bid] = utils.euler2quat(desired_orien)
        sim.forward()

        orig_state_dict = env.unwrapped.get_env_state()
        renderer.env.unwrapped.set_env_state(orig_state_dict)
        # observation = env.get_obs()
        observation = get_qpos(env)

        orig_state_dict = env.get_obs()
    elif 'relocate' in env.name:  # TODO
        env.seed(args.random_seed)
        env.reset()
        renderer.env.reset(seed=args.random_seed)
        sim = env.unwrapped.sim

        # TODO relocate
        target_obj_sid = sim.model.site_name2id("target")
        sim.model.site_pos[target_obj_sid, 0] = np.random.uniform(low=0., high=0.2)
        sim.forward()

        orig_state_dict = env.unwrapped.get_env_state()
        set_state_dict = deepcopy(orig_state_dict)
        set_state_dict.pop('hand_qpos')
        set_state_dict.pop('palm_pos')
        renderer.env.unwrapped.set_env_state(set_state_dict)
        # observation = env.get_obs()
        observation = get_qpos(env)
    elif 'hammer' in env.name:
        env.reset()
        sim = env.unwrapped.sim
        q_dim = 33

        goal_sid = sim.model.site_name2id('nail_goal')
        target_obj_sid = sim.model.site_name2id('S_target')

        # TODO: hammer
        to_setgoal = sim.model.site_pos[goal_sid]
        target_pos = sim.model.site_pos[target_obj_sid]
        direction_vector = to_setgoal - target_pos
        to_setgoal = target_pos + 0.5 * direction_vector
        sim.model.site_pos[goal_sid] = to_setgoal
        sim.forward()

        # obs = get_qpos(env)
        # obj_pos = obs[q_dim+3:q_dim+6]
        # obj_rot = obs[q_dim+6:q_dim+9]
        # objTxyz = obs[q_dim-6:q_dim-3]
        # objRxyz = obs[q_dim-3:q_dim]
        # head_pos = utils.compute_head_pos(obj_pos, obj_rot, objTxyz, objRxyz)

        tool_sid = sim.model.site_name2id('tool')
        tool_pos = sim.data.site_xpos[tool_sid].ravel()

        goal_pos = sim.data.site_xpos[goal_sid].ravel()

        orig_state_dict = env.unwrapped.get_env_state()
        set_state_dict = deepcopy(orig_state_dict)
        set_state_dict.pop('target_pos')
        renderer.env.unwrapped.set_env_state(set_state_dict)
        # observation = env.get_obs()
        observation = get_qpos(env)
    elif 'block' in env.name:  # TODO
        env.reset(seed=args.random_seed)
        renderer.env.reset(seed=args.random_seed)

        # TODO block
        obs = env.unwrapped._get_obs()
        desired_goal = obs['desired_goal']
        target_quanternion = obs['desired_goal'][3:]
        target_euler = quaternion_to_euler(target_quanternion)
        target_euler[2] = np.random.uniform(low=-0.5, high=0)
        tmp_quanternion = Rotation.from_euler('xyz', target_euler).as_quat()
        target_quanternion = np.array([tmp_quanternion[3], tmp_quanternion[0], tmp_quanternion[1], tmp_quanternion[2]])
        target_quanternion = target_quanternion / np.linalg.norm(target_quanternion)
        desired_goal[3:] = target_quanternion
        env.unwrapped.goal = desired_goal
        renderer.env.unwrapped.goal = desired_goal

        # sim = env.unwrapped.sim
        # renderer.env = env
        # observation = env.get_obs()
        observation = get_qpos(env)

        orig_state_dict = env.unwrapped._get_obs()
    else:
        observation = env.reset()

    if 'block' in env.name or 'relocate' in env.name:
        rollout = [renderer.env.render()]
    else:
        ## observations for rendering
        rollout = [observation.copy()]
    # waypoint_prev_loc = observation[0:2]

    total_reward = 0
    # last_t = 0
    score = 0
    done = False

    if hasattr(args, "max_episode_length"):
        max_episode_steps = args.max_episode_length
    else:
        max_episode_steps = env.max_episode_steps
    actions, sequence = None, None
    finish_cnt = 0
    max_episode_steps += 50
    action_hist, target_values = [], []
    obs_diff_list = []
    for t in range(max_episode_steps):
        wandb_logs = {}
        # if t % 10 == 0: print(args.savepath, flush=True)

        ## save state for rendering only
        # state = env.state_vector().copy()

        ## format current observation for conditioning
        horizon = diffusion.horizon
        conditions = {0: observation}
        if 'door' in env.name:
            conditions['door_body_pos'] = orig_state_dict['door_body_pos']
            # set_goal = observation.copy()
            # set_goal[28] = np.pi / 6
            # conditions[diffusion.horizon - 1] = set_goal
        elif 'pen' in env.name:
            q_dim = 30
            obj_pos = orig_state_dict[q_dim-6:q_dim-3]
            desired_orien = orig_state_dict[q_dim+6:q_dim+9]
            delta_pos = orig_state_dict[q_dim+9:q_dim+12]
            desired_pos = obj_pos - delta_pos

            # # set dynamic desized orientation
            # # set theta_z rotation according to t
            # theta_z = t * np.pi / 10
            # Rz = np.array([
            #     [np.cos(theta_z), -np.sin(theta_z), 0],
            #     [np.sin(theta_z), np.cos(theta_z), 0],
            #     [0, 0, 1]
            # ])
            # desired_orien = np.dot(Rz, desired_orien)
            #
            # qs_cur = env.unwrapped.get_env_state()
            # qs_cur["desired_orien"] = utils.euler2quat(desired_orien)
            # env.unwrapped.set_env_state(qs_cur)

            conditions['desired_pen'] = np.concatenate([desired_pos, desired_orien])
        elif 'relocate' in env.name:
            q_dim = 36
            obj_pos = orig_state_dict['obj_pos']
            target_pos = orig_state_dict['target_pos']

            conditions['target_pos'] = target_pos
            target_observation = get_qpos(env)
            target_observation[-3:] = target_pos
            target_observation[-6:-3] = target_pos
            target_observation[-9:-6] = target_pos
            # conditions[horizon-1] = target_observation
        elif 'hammer' in env.name:
            conditions['board_pos'] = orig_state_dict['board_pos']
            conditions['goal_pos'] = goal_pos
            conditions['tool_pos'] = tool_pos

            target_observation = get_qpos(env)
            target_observation[-4:] = np.array([*goal_pos, 0.0])
            conditions[horizon-1] = target_observation
        elif 'block' in env.name:
            conditions['desired_goal'] = orig_state_dict['desired_goal']
            # obs = orig_state_dict['observation']
            # desired_goal = orig_state_dict['desired_goal']
            # obs[-7:] = desired_goal
            # conditions[horizon-1] = np.concatenate([obs, desired_goal], axis=-1)
        elif 'maze' in env.name:
            ## set conditioning xy position to be the goal
            target = env._target
            conditions[diffusion.horizon - 1] = np.array([*target, 0, 0])
            # 63: np.array([5, 1, 0, 0])

        if t % args.plan_horizon == 0:
            # start = time.time()
            action, samples = policy(conditions, batch_size=args.batch_size, verbose=args.verbose,)  # set_goal=eval(args.set_goal))
            # end = time.time()

            # print((end-start), 's')
            # times.append(end-start)
            # if len(times) > 10:
            #     print('Mean:', np.mean(times), 's')
            #     exit(1)
            actions = samples.actions[0]
            sequence = samples.observations[0]
        else:
            if args.plan_each_time:
                action, samples = policy(conditions, batch_size=args.batch_size, verbose=args.verbose,)  # set_goal=eval(args.set_goal))
                actions = samples.actions[0]
                sequence = samples.observations[0]

        if t % args.plan_horizon == args.plan_horizon - 1:
            next_waypoint = sequence[-1].copy() if not args.plan_each_time else sequence[1]
            # next_waypoint[2:] = 0
        else:
            next_waypoint = sequence[t % args.plan_horizon + 1] if not args.plan_each_time else sequence[1]

        next_obs = policy.normalizer.normalize(next_waypoint[None, :], 'observations')
        if args.action_gen_type == 'diffusion':
            action = actions[t % args.plan_horizon] if not args.plan_each_time else actions[0]
            # action = (action - env.act_mid) / env.act_rng
        elif args.action_gen_type == 'inv_model':
            this_waypoint = sequence[t % args.plan_horizon] if not args.plan_each_time else sequence[0]
            this_obs = policy.normalizer.normalize(this_waypoint[None, :], 'observations')
            next_obs = policy.normalizer.normalize(next_waypoint[None, :], 'observations')
            obs_comb = torch.from_numpy(np.concatenate([this_obs, next_obs], axis=-1)).to(dtype=torch.float32, device=device)
            obs_comb = obs_comb.reshape(-1, 2 * this_obs.shape[-1])
            action = diffusion.inv_model(obs_comb)
            action = utils.to_np(action)
            action = policy.normalizer.unnormalize(action, 'actions')
            action = action[0]
        elif args.action_gen_type is None:
            # action = next_waypoint[:2] - state[:2] + (next_waypoint[2:] - state[2:])  # maze PD controller
            # action = next_waypoint - state
            # action = 100 * (next_waypoint - observation)
            action = next_waypoint
            action = action[:-2]
            action = (action - env.act_mid) / env.act_rng
        else:
            raise ValueError(f'Invalid action_gen_type: {args.action_gen_type}')

        # if 'door' in env.name:  # TODO
        #     if finish_cnt > 10:
        #         # action = np.zeros_like(action)
        #         action[0] = action[0] - 0.2

        ## execute action in environment
        if 'block' in env.name:
            _, _, _, _, _ = env.step(action)
            orig_next_observation, reward, terminal, truncated, infos = renderer.env.step(action)
        elif 'relocate' in env.name:
            _, _, _, _ = env.step(action)
            orig_next_observation, reward, terminal, truncated, infos = renderer.env.step(action)
        else:
            orig_next_observation, reward, terminal, infos = env.step(action)

        # if t > 0 and t % args.plan_horizon == 0:
        #     q_dim = 33
        #     sim = env.unwrapped.sim
        #     obs = get_qpos(env)
        #     obj_pos = obs[q_dim + 3:q_dim + 6]
        #     obj_rot = obs[q_dim + 6:q_dim + 9]
        #     objTxyz = obs[q_dim - 6:q_dim - 3]
        #     objRxyz = obs[q_dim - 3:q_dim]
        #     head_pos = utils.calculate_tool_position(obj_pos, obj_rot, objTxyz, objRxyz)
        #
        #     head_pos2 = utils.compute_head_pos(obj_pos, obj_rot, objTxyz, objRxyz)
        #
        #     tool_sid = sim.model.site_name2id('tool')
        #     tool_pos = sim.data.site_xpos[tool_sid].ravel()
        #     pdb.set_trace()

        next_observation = get_qpos(env)
        sim_next = policy.normalizer.normalize(next_observation[None, :], 'observations')

        # calculate the L2 difference between next_obs and sim_next
        obs_diff = np.sqrt(np.sum((next_obs - sim_next) ** 2))
        obs_diff_list.append(obs_diff)

        action_hist.append(action)
        if 'door' in env.name:
            set_goal = eval(args.set_goal)
            door_pos = orig_next_observation[28]
            mse_diff = np.mean((door_pos - set_goal) ** 2)
            target_values.append(door_pos)
            # print("MSE diff:", mse_diff)
        elif 'pen' in env.name:
            obj_orien = orig_next_observation[33:36]
            desired_orien = orig_next_observation[36:39]
            orien_similarity = np.dot(obj_orien, desired_orien)
            # print("Orien similarity:", orien_similarity)
        elif 'relocate' in env.name:
            pos_diff = orig_next_observation[-3:]
            pos_diff = np.sqrt(np.sum(pos_diff ** 2))
            # print("pos_diff:", pos_diff)
        elif 'hammer' in env.name:
            nail_impact = orig_next_observation[-1]
            target_pos = orig_next_observation[-4:-1]
            pos_diff = np.sqrt(np.sum((target_pos - goal_pos) ** 2))
            # print("pos_diff:", pos_diff)
            # print("Nail impact:", nail_impact)

        if 'door' in env.name:
            done = False  # TODO
            if (next_observation[28] - set_goal) * (next_observation[28] - set_goal) < 0.03:  # door_pos
                finish_cnt += 1
                if finish_cnt > 30:
                    done = True
                    # print("Done at timestep:", t)
            else:
                finish_cnt = 0
        elif 'pen' in env.name:
            done = False
            if orien_similarity > 0.94:  # 15 degree
                finish_cnt += 1
                if finish_cnt > 20:
                    done = True
                    # print("Done at timestep:", t)
            else:
                finish_cnt = 0
        elif 'hammer' in env.name:
            done = False
            if pos_diff < 0.015:
                finish_cnt += 1
                if finish_cnt > 30:
                    done = True
                    # print("Done at timestep:", t)
            else:
                finish_cnt = 0
        elif 'block' in env.name:
            done = infos.get('is_success', False)
            if done:
                # print("Done at timestep:", t)
                pass
        elif 'relocate' in env.name:
            done = infos.get('success', False)
            if done:
                # print("Done at timestep:", t)
                pass
        else:
            done = terminal or infos.get('goal_achieved', False)
            # done = False

        # ## print reward and score
        # total_reward += reward
        # score = env.get_normalized_score(total_reward) if 'block' not in env.name and 'relocate' not in env.name else total_reward
        # print(
        #     f't: {t} | r: {reward:.2f} |  R: {total_reward:.2f} | score: {score:.4f} | '
        #     f'values: {samples.values} | scale: {args.scale}',
        #     flush=True,
        # )
        # wandb_logs["rollout/reward"] = reward
        # wandb_logs["rollout/total_reward"] = total_reward
        # wandb_logs["rollout/values"] = score
        # # guide_specific_metrics = guide.metrics(np.concatenate([samples.actions, samples.observations], axis=-1))
        # # for key, value in guide_specific_metrics.items():
        # #     wandb_logs[f"rollout/guide_{key}"] = value[0].item()
        #
        # if 'block' in env.name or 'relocate' in env.name:
        #     frame = renderer.env.render()
        #     rollout.append(frame.copy())
        # else:
        #     ## update rollout observations
        #     rollout.append(next_observation.copy())
        #
        # if t % args.vis_freq == 0 or terminal or done or t == max_episode_steps - 1:
        #     print("Begin rendering", flush=True)
        #     if 'block' in env.name or 'relocate' in env.name:
        #         if t > 0:
        #             renderer.composite_block(join(args.savepath, f'rollout_{t}.mp4'), rollout, ncol=1)
        #     else:
        #         savepath = os.path.join(args.savepath, f'{t}.mp4')
        #         if 'door' in env.name:
        #             door_body_pos = conditions['door_body_pos'].reshape((1, 1, -1))
        #             B, H, _ = samples.observations.shape
        #             render_obs = np.concatenate([samples.observations, np.tile(door_body_pos, (B, H, 1))], axis=-1)
        #         elif 'hammer' in env.name:
        #             board_pos = conditions['board_pos'].reshape((1, 1, -1))
        #             B, H, _ = samples.observations.shape
        #             render_obs = np.concatenate([samples.observations, np.tile(board_pos, (B, H, 1))], axis=-1)
        #         else:
        #             render_obs = samples.observations
        #         # renderer.composite(savepath, render_obs)
        #         renderer.composite(savepath, render_obs[0, ...][None, ...], ncol=1)
        #
        #         # renderer.render_plan(join(args.savepath, f'{t}_plan.mp4'), samples.actions, samples.observations, state)
        #
        #         ## save rollout thus far
        #         if 'door' in env.name:
        #             to_render_rollout = np.concatenate([np.array(rollout)[None], np.tile(door_body_pos, (1, len(rollout), 1))], axis=-1)
        #         elif 'hammer' in env.name:
        #             to_render_rollout = np.concatenate([np.array(rollout)[None], np.tile(board_pos, (1, len(rollout), 1))], axis=-1)
        #         else:
        #             to_render_rollout = np.array(rollout)[None]
        #
        #         if t > 0:
        #             renderer.composite(join(args.savepath, f'rollout_{t}.mp4'), to_render_rollout, ncol=1)
        #
        # ## render every `args.vis_freq` steps
        # # logger.log(t, samples, state, rollout)  # TODO
        #
        # wandb.log(wandb_logs, step=t)

        if terminal or done:
            break

        observation = next_observation

    # rewards.append(total_reward)
    # scores.append(score)
    obs_diff_list = np.array(obs_diff_list)
    print("Mean obs_diff:", np.mean(obs_diff_list))

    # # print and save action_hist and target_values
    # action_hist = np.array(action_hist)
    # target_values = np.array(target_values)
    # np.save(join(args.savepath, 'action_hist.npy'), action_hist)
    # np.save(join(args.savepath, 'target_values.npy'), target_values)
    # print("Action hist:", action_hist)
    # print("Target values:", target_values)

# print(rewards)
# print(scores)
# print("mean rewards:", np.mean(rewards))
# print("mean scores:", np.mean(scores))

## write results to json file at `args.savepath`
wandb_logs = logger.finish(t, np.mean(scores), np.mean(rewards), terminal, diffusion_experiment)
wandb.log(wandb_logs)
