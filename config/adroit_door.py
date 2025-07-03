import socket

from diffuser.utils import watch

#------------------------ base ------------------------#

## automatically make experiment names for planning
## by labelling folders with these args

diffusion_args_to_watch = [
    ('prefix', ''),
    ('horizon', 'H'),
    ('n_diffusion_steps', 'T'),
]


plan_args_to_watch = [
    ('prefix', ''),
    ##
    ('horizon', 'H'),
    ('n_diffusion_steps', 'T'),
    ('value_horizon', 'V'),
    ('discount', 'd'),
    ('normalizer', ''),
    ('batch_size', 'b'),
    ##
    ('conditional', 'cond'),
]

logbase = 'logs'

base = {
    'diffusion': {
        ## model
        'model': 'models.TemporalUnet',
        'diffusion': 'models.GaussianDynDiffusion',
        'horizon': 32,  # 256,
        'n_diffusion_steps': 20,  # 256,
        'action_weight': 10,
        'loss_weights': None,
        'loss_discount': 1,
        'predict_epsilon': False,
        'dim_mults': (1, 2, 4, 8),
        'attention': False,
        'renderer': 'utils.MarinaRenderer',
        'ignore_action': False,
        'returns_condition': False,  # classifier-free
        'inv_model_type': 'OpenGoalMLP',  # 'SimpleMLP',
        'hidden_dim': 128,
        # inverse
        'train_only_inv': False,
        'train_inv': False,

        'train_dyn': True,
        'dyn_model_type': None, # 'DynModel_Multistep',

        'diffusion_loadpath': None,

        ## dataset
        'loader': 'datasets.SequenceDataset',
        'termination_penalty': None,
        'normalizer': 'GaussianNormalizer',
        'preprocess_fns': [],
        'clip_denoised': False,
        'use_padding': False,
        'max_path_length': 200,

        ## serialization
        'logbase': logbase,
        'prefix': 'diffusion_dyn/defaults',
        'exp_name': watch(diffusion_args_to_watch),

        ## training
        'n_steps_per_epoch': 10000,
        'loss_type': 'l2',
        'n_train_steps': 1.2e5,  #1e6,
        'batch_size': 256,
        'learning_rate': 2e-4,
        'gradient_accumulate_every': 2,
        'ema_decay': 0.995,
        'save_freq': 20000,
        'sample_freq': 20000,
        'n_saves': 5,
        'save_parallel': False,
        'n_reference': 8,
        'bucket': None,
        'device': 'cuda',
        'seed': None,

    },

    'plan': {
        'guide': 'sampling.AdroitDoorGuide',  #'sampling.AdroitDoorLLMGuide',  # 'sampling.AdroitDoorGuide',
        # 'guide': 'sampling.NaiveDoorGuide',
        'policy': 'sampling.GuidedPolicy',
        'batch_size': 8,
        'preprocess_fns': [],
        'device': 'cuda',
        'seed': None,

        # 'dynmodel': 'dynamics.DynamicsModel',

        ## sample_kwargs
        'n_guide_steps': 2,
        'scale': 1000.,
        't_stopgrad': 2,
        'scale_grad_by_std': True,

        ## condition
        'custom_target': None,
        'plan_each_time': False,

        'action_gen_type': 'diffusion',  # 'inv_model',

        ## serialization
        'loadbase': None,
        'logbase': logbase,
        'prefix': 'plans_dyn/',
        'exp_name': watch(diffusion_args_to_watch),
        'vis_freq': 100,  #25,  # 100,
        'max_render': 8,

        ## diffusion model
        'horizon': 32,
        'n_diffusion_steps': 20,

        'plan_horizon': 32,  # 64,

        'set_goal': "np.pi * 1. / 2.",

        ## value function
        # 'discount': 0.997,

        ## loading
        'timestamp': '20241012-181048',
        'diffusion_loadpath': 'f:diffusion_dyn/defaults_H{horizon}_T{n_diffusion_steps}',
        # 'value_loadpath': 'f:values/defaults_H{horizon}_T{n_diffusion_steps}_d{discount}',

        'diffusion_epoch': 'latest',
        # 'value_epoch': 'latest',

        'random_seed': 51,

        'verbose': True,
        'suffix': 'f:{random_seed}',
    },
}


#------------------------ overrides ------------------------#


hopper_medium_expert_v2 = {
    'plan': {
        'scale': 0.0001,
        't_stopgrad': 4,
    },
}


halfcheetah_medium_replay_v2 = halfcheetah_medium_v2 = halfcheetah_medium_expert_v2 = {
    'diffusion': {
        'horizon': 4,
        'dim_mults': (1, 4, 8),
        'attention': True,
    },
    'values': {
        'horizon': 4,
        'dim_mults': (1, 4, 8),
    },
    'plan': {
        'horizon': 4,
        'scale': 0.001,
        't_stopgrad': 4,
    },
}
