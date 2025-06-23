import diffuser.utils as utils
import wandb
import datetime
import torch
import random
import string
import pdb
import os
from tensorboardX import SummaryWriter


# os.environ["CUDA_VISIBLE_DEVICES"] = "2"
# export MUJOCO_GL=egl

# -----------------------------------------------------------------------------#
# ----------------------------------- setup -----------------------------------#
# -----------------------------------------------------------------------------#

class Parser(utils.Parser):
    # dataset: str = 'maze2d-large-v1'
    # config: str = 'config.maze2d'
    # dataset: str = 'door-expert-v1'
    # config: str = 'config.adroit_door'
    # dataset: str = 'block-expert-v1'
    # config: str = 'config.shadow_block'
    dataset: str = 'relocate-expert-v1'
    config: str = 'config.adroit_relocate'


args = Parser().parse_args('diffusion')
timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
args.savepath = os.path.join(args.savepath, timestamp)
if not os.path.exists(args.savepath):
    os.makedirs(args.savepath)


def initialize_wandb(timestamp):
    # Generate a unique directory name with a timestamp and 10 random characters
    # random_chars = ''.join(random.choices(string.ascii_lowercase + string.digits, k=10))
    # unique_dir = f"{timestamp}-{random_chars}"
    #
    # wandb_dir = os.path.join(args.logbase, args.exp_name, 'diffusion', 'wandb', unique_dir)

    # os.makedirs(wandb_dir, exist_ok=True)
    wandb_prj = '-inv' if 'inv' in args.config else ''

    wandb.init(
        project=f'diffusion-adroit-train{wandb_prj}',
        # dir=wandb_dir,
        name=args.exp_name + '-' + timestamp,
        config=args.__dict__,
    )

# -----------------------------------------------------------------------------#
# ---------------------------------- dataset ----------------------------------#
# -----------------------------------------------------------------------------#

dataset_config = utils.Config(
    args.loader,
    savepath=(args.savepath, 'dataset_config.pkl'),
    env =args.dataset,
    horizon=args.horizon,
    normalizer=args.normalizer,
    preprocess_fns=args.preprocess_fns,
    use_padding=args.use_padding,
    max_path_length=args.max_path_length,
    custom_ds_path=args.custom_ds_path if hasattr(args, 'custom_ds_path') else None,
)

render_config = utils.Config(
    args.renderer,
    savepath=(args.savepath, 'render_config.pkl'),
    env=args.dataset,
)

dataset = dataset_config()
renderer = render_config()

observation_dim = dataset.observation_dim
action_dim = dataset.action_dim

print(f'Observation dim: {observation_dim} | Action dim: {action_dim}')

# -----------------------------------------------------------------------------#
# ------------------------------ model & trainer ------------------------------#
# -----------------------------------------------------------------------------#

model_config = utils.Config(
    args.model,
    savepath=(args.savepath, 'model_config.pkl'),
    horizon=args.horizon,
    transition_dim=observation_dim + action_dim,
    cond_dim=observation_dim,
    dim_mults=args.dim_mults,
    attention=args.attention,
    device=args.device,
)

diffusion_config = utils.Config(
    args.diffusion,
    savepath=(args.savepath, 'diffusion_config.pkl'),
    horizon=args.horizon,
    observation_dim=observation_dim,
    action_dim=action_dim,
    n_timesteps=args.n_diffusion_steps,
    loss_type=args.loss_type,
    clip_denoised=args.clip_denoised,
    predict_epsilon=args.predict_epsilon,
    ## loss weighting
    action_weight=args.action_weight,
    loss_weights=args.loss_weights,
    loss_discount=args.loss_discount,
    device=args.device,
    hidden_dim=args.hidden_dim,
    ignore_action=args.ignore_action,
    train_inv=args.train_inv,
    inv_model_type=args.inv_model_type,
    train_only_inv=args.train_only_inv,
    returns_condition=args.returns_condition,
    train_dyn=args.train_dyn,
    dyn_model_type=args.dyn_model_type,
)

trainer_config = utils.Config(
    utils.Trainer,
    savepath=(args.savepath, 'trainer_config.pkl'),
    train_batch_size=args.batch_size,
    train_lr=args.learning_rate,
    gradient_accumulate_every=args.gradient_accumulate_every,
    ema_decay=args.ema_decay,
    sample_freq=args.sample_freq,
    save_freq=args.save_freq,
    label_freq=int(args.n_train_steps // args.n_saves),
    save_parallel=args.save_parallel,
    results_folder=args.savepath,
    bucket=args.bucket,
    n_reference=args.n_reference,
    task=args.dataset,
)

# -----------------------------------------------------------------------------#
# -------------------------------- instantiate --------------------------------#
# -----------------------------------------------------------------------------#

model = model_config()

diffusion = diffusion_config(model)

load_pretrain = args.diffusion_loadpath is not None
if load_pretrain:
    # load diffusion model and value function from disk
    diffusion_experiment = utils.load_diffusion(
        args.loadbase, args.dataset, args.diffusion_loadpath, args.timestamp,
        epoch=args.diffusion_epoch, seed=args.seed,
    )

    diffusion = diffusion_experiment.diffusion
    print("Loaded diffusion model from disk")

trainer = trainer_config(diffusion, dataset, renderer)

# -----------------------------------------------------------------------------#
# ------------------------ test forward & backward pass -----------------------#
# -----------------------------------------------------------------------------#

utils.report_parameters(model)

print('Testing forward...', end=' ', flush=True)
batch = utils.batchify(dataset[0])
loss, _ = diffusion.loss(*batch)
loss.backward()
print('✓')

# -----------------------------------------------------------------------------#
# --------------------------------- main loop ---------------------------------#
# -----------------------------------------------------------------------------#

initialize_wandb(timestamp)
n_epochs = int(args.n_train_steps // args.n_steps_per_epoch)

for i in range(n_epochs):
    print(f'Epoch {i} / {n_epochs} | {args.savepath}')
    trainer.train(n_train_steps=args.n_steps_per_epoch, current_epoch=i)

wandb.finish()
