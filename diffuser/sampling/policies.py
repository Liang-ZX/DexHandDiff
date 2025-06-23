from collections import namedtuple
import torch
import einops
import pdb

import diffuser.utils as utils
from diffuser.datasets.preprocessing import get_policy_preprocess_fn


Trajectories = namedtuple('Trajectories', 'actions observations values')


class GuidedPolicy:

    def __init__(self, guide, diffusion_model, normalizer, preprocess_fns, env, **sample_kwargs):
        self.guide = guide
        self.diffusion_model = diffusion_model
        self.normalizer = normalizer
        self.action_dim = diffusion_model.action_dim
        self.preprocess_fn = get_policy_preprocess_fn(preprocess_fns)
        self.sample_kwargs = sample_kwargs
        self.env = env

        self.guide.set_normalizer(normalizer)

    def __call__(self, conditions, batch_size=1, verbose=True, **kwargs):
        plan_flag = False
        conditions = {k: self.preprocess_fn(v) for k, v in conditions.items()}
        conditions = self._format_conditions(conditions, batch_size)

        ## run reverse diffusion process
        samples = self.diffusion_model(conditions, guide=self.guide, verbose=verbose, plan_flag=plan_flag, **self.sample_kwargs, **kwargs)
        trajectories = utils.to_np(samples.trajectories)

        ## extract action [ batch_size x horizon x transition_dim ]
        actions = trajectories[:, :, :self.action_dim]
        actions = self.normalizer.unnormalize(actions, 'actions')

        ## extract first action
        action = actions[0, 0]

        normed_observations = trajectories[:, :, self.action_dim:]
        observations = self.normalizer.unnormalize(normed_observations, 'observations')

        trajectories = Trajectories(actions, observations, samples.values)
        return action, trajectories

    @property
    def device(self):
        parameters = list(self.diffusion_model.parameters())
        return parameters[0].device

    def _format_conditions(self, conditions, batch_size):
        local_cache = {}
        special_keys = ['door_body_pos', 'desired_pen', 'board_pos', 'goal_pos', 'tool_pos', 'desired_goal', 'target_pos']
        for special_key in special_keys:
            if special_key in conditions:
                local_cache[special_key] = conditions[special_key]
                del conditions[special_key]

        conditions = utils.apply_dict(
            self.normalizer.normalize,
            conditions,
            'observations',
        )

        for special_key in special_keys:
            if special_key in local_cache:
                conditions[special_key] = local_cache[special_key]

        conditions = utils.to_torch(conditions, dtype=torch.float32, device='cuda')
        conditions = utils.apply_dict(
            einops.repeat,
            conditions,
            'd -> repeat d', repeat=batch_size,
        )
        return conditions


class NoGuidedPolicy(GuidedPolicy):
    """
    TODO not used yet
    """
    def __call__(self, conditions, batch_size=1, verbose=True):
        conditions = {}
        return super().__call__(conditions, batch_size, verbose)