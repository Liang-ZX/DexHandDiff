import os
import copy
import numpy as np
import torch
import einops
import pdb

from .arrays import batch_to_device, to_np, to_device, apply_dict
from .timer import Timer
from .cloud import sync_logs
import wandb
import imageio

def cycle(dl):
    while True:
        for data in dl:
            yield data

class EMA():
    '''
        empirical moving average
    '''
    def __init__(self, beta):
        super().__init__()
        self.beta = beta

    def update_model_average(self, ma_model, current_model):
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new


class Trainer(object):
    def __init__(
        self,
        diffusion_model,
        dataset,
        renderer,
        ema_decay=0.995,
        train_batch_size=32,
        train_lr=2e-5,
        gradient_accumulate_every=2,
        step_start_ema=2000,
        update_ema_every=10,
        log_freq=100,
        sample_freq=1000,
        save_freq=1000,
        label_freq=100000,
        save_parallel=False,
        results_folder='./results',
        n_reference=8,
        bucket=None,
        task=None,
        ignore_action=False,
    ):
        super().__init__()
        self.task = task
        self.model = diffusion_model
        self.ema = EMA(ema_decay)
        self.ema_model = copy.deepcopy(self.model)
        self.update_ema_every = update_ema_every
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.step_start_ema = step_start_ema
        self.log_freq = log_freq
        self.sample_freq = sample_freq
        self.save_freq = save_freq
        self.label_freq = label_freq
        self.save_parallel = save_parallel
        self.n_render_samples = 4
        self.ignore_action = ignore_action

        self.batch_size = train_batch_size
        self.gradient_accumulate_every = gradient_accumulate_every

        self.dataset = dataset
        self.dataloader = cycle(torch.utils.data.DataLoader(
            self.dataset, batch_size=train_batch_size, num_workers=8, shuffle=True, pin_memory=True
        ))
        self.dataloader_vis = cycle(torch.utils.data.DataLoader(
            self.dataset, batch_size=1, num_workers=8, shuffle=True, pin_memory=True
        ))
        self.renderer = renderer

        # TODO: pay attention
        # for name, param in diffusion_model.named_parameters():
        #     if name.startswith('inv_model'):
        #         param.requires_grad = False

        self.optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, diffusion_model.parameters()), lr=train_lr)

        self.logdir = results_folder
        self.bucket = bucket
        self.n_reference = n_reference

        self.reset_parameters()
        self.step = 0

    def reset_parameters(self):
        self.ema_model.load_state_dict(self.model.state_dict())

    def step_ema(self):
        if self.step < self.step_start_ema:
            self.reset_parameters()
            return
        self.ema.update_model_average(self.ema_model, self.model)

    #-----------------------------------------------------------------------------#
    #------------------------------------ api ------------------------------------#
    #-----------------------------------------------------------------------------#

    def train(self, n_train_steps, current_epoch=0):

        timer = Timer()
        for step in range(n_train_steps):
            to_log = {}
            for i in range(self.gradient_accumulate_every):
                batch = next(self.dataloader)
                batch = batch_to_device(batch, self.device)

                if self.ignore_action:
                    # set all actions to 0
                    batch.trajectories[:, :, :self.dataset.action_dim] = 0.0

                loss, infos = self.model.loss(*batch, step=current_epoch*n_train_steps+step)
                loss = loss / self.gradient_accumulate_every
                loss.backward()

            self.optimizer.step()
            self.optimizer.zero_grad()

            ### update ema
            if self.step % self.update_ema_every == 0:
                self.step_ema()

            ### save model
            if self.step % self.save_freq == 0:
                assert self.task is not None, "task must be specified"
                label = self.step // self.label_freq * self.label_freq
                self.save(label)

            ### log
            if self.step % self.log_freq == 0:
                infos_str = ' | '.join([f'{key}: {val:8.4f}' for key, val in infos.items()])
                to_log.update(infos)
                to_log.update({'loss': loss})
                print(f'{self.step}: {loss:8.4f} | {infos_str} | t: {timer():8.4f}', flush=True)

            # TODO
            # if self.step == 0 and self.sample_freq:
            #     self.render_reference(self.n_reference)
            #     # to_log["reference"] = [wandb.Video(img_ref, fps=20, format="mp4")]
            #
            # if self.sample_freq and self.step % self.sample_freq == 0:
            #     self.render_samples()
            #     # to_log["samples"] = [wandb.Video(img_) for img_ in img_samples]

            self.step += 1
            wandb.log(to_log, step=self.step, commit=True if self.step % 1000 == 0 else False)

    def save(self, epoch):
        '''
            saves model and ema to disk;
            syncs to storage bucket if a bucket is specified
        '''
        data = {
            'step': self.step,
            'model': self.model.state_dict(),
            'ema': self.ema_model.state_dict()
        }
        savepath = os.path.join(self.logdir, f'state_{epoch}.pt')
        torch.save(data, savepath)
        print(f'[ utils/training ] Saved model to {savepath}', flush=True)
        if self.bucket is not None:
            sync_logs(self.logdir, bucket=self.bucket, background=self.save_parallel)

    def load(self, epoch):
        '''
            loads model and ema from disk
        '''
        loadpath = os.path.join(self.logdir, f'state_{epoch}.pt')
        data = torch.load(loadpath)

        self.step = data['step']
        if "values" in loadpath:
            self.model.load_state_dict(data['model'], strict=False)
            self.ema_model.load_state_dict(data['ema'], strict=False)
        else:
            self.model.load_state_dict(data['model'])
            self.ema_model.load_state_dict(data['ema'])

    def load_pretrain(self, epoch, pretrain_path):
        '''
            loads model and ema from disk
        '''
        loadpath = os.path.join(pretrain_path, f'state_{epoch}.pt')
        data = torch.load(loadpath)

        # self.step = data['step']
        self.model.load_state_dict(data['model'], strict=False)
        self.ema_model.load_state_dict(data['ema'], strict=False)

    #-----------------------------------------------------------------------------#
    #--------------------------------- rendering ---------------------------------#
    #-----------------------------------------------------------------------------#

    def render_reference(self, batch_size=10):
        '''
            renders training points
        '''

        ## get a temporary dataloader to load a single batch
        dataloader_tmp = cycle(torch.utils.data.DataLoader(
            self.dataset, batch_size=batch_size, num_workers=0, shuffle=True, pin_memory=True
        ))
        batch = dataloader_tmp.__next__()
        dataloader_tmp.close()

        ## get trajectories and condition at t=0 from batch
        trajectories = to_np(batch.trajectories)
        conditions = to_np(batch.conditions[0])[:,None]

        batch_size, horizon, _ = trajectories.shape

        ## [ batch_size x horizon x observation_dim ]
        normed_observations = trajectories[:, :, self.dataset.action_dim:]
        observations = self.dataset.normalizer.unnormalize(normed_observations, 'observations')

        normed_actions = trajectories[:, :, :self.dataset.action_dim]
        actions = self.dataset.normalizer.unnormalize(normed_actions, 'actions')

        if 'door' in type(self.dataset.env).__name__.lower():
            door_body_pos = to_np(batch.conditions['door_body_pos'])[:, None, :]
            door_body_pos = np.tile(door_body_pos, (1, horizon, 1))
            observations = np.concatenate([observations, door_body_pos], axis=-1)
        elif 'hammer' in type(self.dataset.env).__name__.lower():
            board_pos = to_np(batch.conditions['board_pos']).reshape(-1)
            board_pos = np.tile(board_pos, (batch_size, horizon, 1))
            observations = np.concatenate([observations, board_pos], axis=-1)

        savepath = os.path.join(self.logdir, f'_sample-reference.mp4')
        self.renderer.composite(savepath, observations)

    def render_samples(self, batch_size=2, n_samples=2, use_action=False):
        '''
            renders samples from (ema) diffusion model
        '''
        if use_action:
            n_samples = 1
        img_res = []
        for i in range(batch_size):

            ## get a single datapoint
            batch = self.dataloader_vis.__next__()
            conditions = to_device(batch.conditions, self.device)

            ## repeat each item in conditions `n_samples` times
            conditions = apply_dict(
                einops.repeat,
                conditions,
                'b d -> (repeat b) d', repeat=n_samples,
            )

            ## [ n_samples x horizon x (action_dim + observation_dim) ]
            samples = self.ema_model(conditions)
            trajectories = to_np(samples.trajectories) # (n_samples, T, act_dim+obs_dim)
            # chains = to_np(samples.chains) # (n_samples, horizon, T, act_dim+obs_dim)

            if not use_action:
                ## [ n_samples x horizon x observation_dim ]
                normed_observations = trajectories[:, :, self.dataset.action_dim:] # (n_samples, T, obs_dim)
                # normed_chains = chains[:, :, :, self.dataset.action_dim:] # (n_samples, horizon, T, obs_dim)

                # [ 1 x 1 x observation_dim ]
                normed_conditions = to_np(batch.conditions[0])[:,None]

                ## [ n_samples x (horizon + 1) x observation_dim ]
                normed_observations = np.concatenate([
                    np.repeat(normed_conditions, n_samples, axis=0),
                    normed_observations
                ], axis=1)

                ## [ n_samples x (horizon + 1) x observation_dim ]
                observations = self.dataset.normalizer.unnormalize(normed_observations, 'observations')
                # chains = self.dataset.normalizer.unnormalize(normed_chains, 'observations')
                if 'door' in type(self.dataset.env).__name__.lower():
                    door_body_pos = to_np(batch.conditions['door_body_pos']).reshape(1, 1, -1)
                    door_body_pos = np.tile(door_body_pos, (n_samples, observations.shape[1], 1))
                    observations = np.concatenate([observations, door_body_pos], axis=-1)
                elif 'hammer' in type(self.dataset.env).__name__.lower():
                    board_pos = to_np(batch.conditions['board_pos']).reshape(1, 1, -1)
                    board_pos = np.tile(board_pos, (n_samples, observations.shape[1], 1))
                    observations = np.concatenate([observations, board_pos], axis=-1)
                rollout = observations

            else:
                normed_actions = trajectories[:, :, :self.dataset.action_dim]

                # [ 1 x 1 x observation_dim ]
                normed_conditions = to_np(batch.conditions[0])
                door_body_pos = to_np(batch.conditions['door_body_pos']).reshape(-1)
                pdb.set_trace()
                observation = self.dataset.normalizer.unnormalize(normed_conditions, 'observations')[:, None]
                qpos = np.concatenate([observation.squeeze(), door_body_pos])
                rollout = [qpos.copy()]
                self.renderer.set_qpos(qpos)

                ## [ n_samples x (horizon + 1) x observation_dim ]
                actions = self.dataset.normalizer.unnormalize(normed_actions, 'actions')
                for action in actions:
                    next_observation, reward, terminal, infos = self.renderer.env.unwrapped.step(action)
                    done = terminal or infos.get('goal_achieved', False)
                    next_observation = self.renderer.get_qpos()
                    rollout.append(next_observation.copy())

            savepath = os.path.join(self.logdir, f'sample-{self.step}-{i}.mp4')
            # img_res.append(self.renderer.composite(savepath, observations))
            self.renderer.composite(savepath, rollout)

