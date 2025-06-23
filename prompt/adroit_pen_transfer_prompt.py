import pdb

from langchain.prompts import PromptTemplate

intro = """You are an expert in robotics, diffusion model, reinforcement learning, and code generation.
We are going to use an Adroit Shadow Hand to complete given tasks. The action space of the robot is a normalized `Box(-1.0, 1.0, (28,), float32)`. 

Now I want you to help me write a guidance function for a diffusion-based planner. 
1. The guidance function is used to steer the sampling process toward desired outcomes during the reverse diffusion process. 
2. The guidance function should be differentiable, which computes a scalar reward indicating how well each intermediate trajectory aligns with the task objectives.
"""

interaction_prompt = """

In manipulation tasks involving interaction with an object, such as rotating a pen, note that we cannot directly control the object's state. Thus, the guidance function should consider a two-phase approach:
Phase 1 (Pre-Interaction Phase): The guidance function should focus solely on guiding the hand's state to align with the object's handle or interaction point.
Phase 2 (Post-Interaction Phase): Once the hand is in contact with the object, the guidance function should aim to move the object towards achieving the task goal. During this phase, the guidance function typically include the following components (some part is optional, so only include them if really necessary):
1. difference between the current state of the object and its goal state
2. dynamics constraints to ensure the interactions between the hand and the object are physically plausible
3. regularization of the object's state change (e.g., encourage the hand joint movement to enhance interaction with the object).
4. [optional] extra constraint of the target object, which is often implied by the task instruction
5. [optional] extra constraint of the robot, which is often implied by the task instruction
...
"""

environment_description = """

Environment Description:
class BaseEnv(gym.Env):
    self.hand : AdroitHand     # The Adroit Shadow Hand used in the environment
    self.pen : Pen             # The Pen object in the environment
    self.target : Target       # The target orientation for the pen
    self.dt : float            # The time between two actions, in seconds

    def get_obs(self) -> np.ndarray[(36,)]:
        # Returns the observation vector
        obs = np.concatenate([
            self.hand.get_joint_positions(),                      # Indices 0-23
            self.pen.get_qpos()                                   # Indices 24-29
            self.pen.get_relative_rotation(),                     # Indices 30-32
            self.target.get_relative_rotation(),                  # Indices 33-35
        ])
        return obs

class AdroitHand:
    self.wrist : Wrist         # The wrist component of the hand
    self.fingers : Fingers     # The fingers of the hand
    self.palm : Palm           # The palm of the hand

    def get_joint_positions(self) -> np.ndarray[(24,)]:
        # Returns the angular positions of all joints in the hand
        return np.array([
            self.wrist.wrist_joint_1.angle,       # Index 0: WRJ1
            self.wrist.wrist_joint_0.angle,       # Index 1: WRJ0
            # Finger joints
            self.fingers.ffj3.angle,              # Index 2: FFJ3
            self.fingers.ffj2.angle,              # Index 3: FFJ2
            self.fingers.ffj1.angle,              # Index 4: FFJ1
            self.fingers.ffj0.angle,              # Index 5: FFJ0
            self.fingers.mfj3.angle,              # Index 6: MFJ3
            self.fingers.mfj2.angle,              # Index 7: MFJ2
            self.fingers.mfj1.angle,              # Index 8: MFJ1
            self.fingers.mfj0.angle,              # Index 9: MFJ0
            self.fingers.rfj3.angle,              # Index 10: RFJ3
            self.fingers.rfj2.angle,              # Index 11: RFJ2
            self.fingers.rfj1.angle,              # Index 12: RFJ1
            self.fingers.rfj0.angle,              # Index 13: RFJ0
            self.fingers.lfj4.angle,              # Index 14: LFJ4
            self.fingers.lfj3.angle,              # Index 15: LFJ3
            self.fingers.lfj2.angle,              # Index 16: LFJ2
            self.fingers.lfj1.angle,              # Index 17: LFJ1
            self.fingers.lfj0.angle,              # Index 18: LFJ0
            self.fingers.thj4.angle,              # Index 19: THJ4
            self.fingers.thj3.angle,              # Index 20: THJ3
            self.fingers.thj2.angle,              # Index 21: THJ2
            self.fingers.thj1.angle,              # Index 22: THJ1
            self.fingers.thj0.angle               # Index 23: THJ0
        ])

class Wrist:
    self.wrist_joint_1 : HingeJoint  # WRJ1
    self.wrist_joint_0 : HingeJoint  # WRJ0

class Fingers:
    # Forefinger joints
    self.ffj3 : HingeJoint  # FFJ3
    self.ffj2 : HingeJoint  # FFJ2
    self.ffj1 : HingeJoint  # FFJ1
    self.ffj0 : HingeJoint  # FFJ0

    # Middle finger joints
    self.mfj3 : HingeJoint  # MFJ3
    self.mfj2 : HingeJoint  # MFJ2
    self.mfj1 : HingeJoint  # MFJ1
    self.mfj0 : HingeJoint  # MFJ0

    # Ring finger joints
    self.rfj3 : HingeJoint  # RFJ3
    self.rfj2 : HingeJoint  # RFJ2
    self.rfj1 : HingeJoint  # RFJ1
    self.rfj0 : HingeJoint  # RFJ0

    # Little finger joints
    self.lfj4 : HingeJoint  # LFJ4
    self.lfj3 : HingeJoint  # LFJ3
    self.lfj2 : HingeJoint  # LFJ2
    self.lfj1 : HingeJoint  # LFJ1
    self.lfj0 : HingeJoint  # LFJ0

    # Thumb joints
    self.thj4 : HingeJoint  # THJ4
    self.thj3 : HingeJoint  # THJ3
    self.thj2 : HingeJoint  # THJ2
    self.thj1 : HingeJoint  # THJ1
    self.thj0 : HingeJoint  # THJ0

class Palm:
    self.pose : ObjectPose         # The 3D position and orientation of the palm

    def get_position(self) -> np.ndarray[(3,)]:
        # Returns the position of the palm in world coordinates
        return self.pose.position

class Pen:
    self.pose : ObjectPose         # The 3D position and orientation of the pen
    self.qpos : np.ndarray[(6,)]   # The qpos values of the pen's joints

    def get_position(self) -> np.ndarray[(3,)]:
        # Returns the position of the pen in world coordinates
        return self.pose.position

    def get_relative_rotation(self) -> np.ndarray[(3,)]:
        # Returns the relative rotation of the pen
        return self.pose.orientation

    def get_position_to_target(self, target: Target) -> np.ndarray[(3,)]:
        # Returns the position vector from the pen to the target
        return target.pose.position - self.pose.position

    def get_rotation_to_target(self, target: Target) -> np.ndarray[(3,)]:
        # Returns the rotation vector from the pen to the target
        return target.pose.orientation - self.pose.orientation
        
    def get_qpos(self) -> np.ndarray[(6,)]:
        # Returns the qpos values of the pen's joints
        return self.qpos

class Target:
    self.pose : ObjectPose         # The 3D position
"""

additional_knowledge = """

Additional knowledge:
1. All angles are expressed in radians.
2. The input `normed_obs` is a tensor with shape (B, H, obs_dim), `normed_actions` is a tensor with shape (B, H, act_dim), where B is the batch size, H is the horizon length. The normed_obs is gotten from `normed_obs = get_obs()`.
3. If you need to match the observations or actions to some explicit value and if not without_normalizer, you should unnormalize them using `self.unnormalize(normed_obs, is_obs=True)`.
4. If `dyn_model` is provided, please call `self.cal_dyn_reward(state=normed_obs, action=normed_actions)` to calculates the reward for dynamics inconsistency (a scalar value) between generated states and actions. Only consider it in phase 2. Pay attention the input should be normed_obs and normed_actions before unnormalizing them.
5. Use L2 distance via `torch.norm(,p=2)` to calculate all the difference instead of mse loss or `torch.abs`. For terms where the last dimension is 1 (such as angles), we should use torch.squeeze to remove that dimension before calculating the norm at dimension 1, rather than dimension 2.
"""

zero_shot_hint = """

You are allowed to use any existing Python package if applicable, but only use them when absolutely necessary. Please import the required packages at the beginning of the function. 

I want it to fulfill the following task: {instruction}
1. Please think step by step and explain what it means in the context of this environment;
2. Then write a differentiable guidance function that guides the planner to generate actions smoothly based on the current normed state and action, with the function prototype as `def guidance_fn(self, normed_obs, normed_actions, dyn_model=None, without_normalizer=False)`. The function should return the `reward` as a torch.Tensor of shape `(B,)`;
3. All the reward including the goal achieving reward should be across all horizon steps. For some term, use `torch.mean()` to accumulate reward over the horizon.
4. Take care of variables' type, never use functions or variables not provided. Ensure that all operations are compatible with PyTorch tensors and the function is differentiable. Do not use any absolute value operation and inplace operations, e.g. `x += 1`, `x[0] = 1`, using `x = x + 1` instead. 
5. Pay attention to the physical meaning of each dimension in the observation and action data as explained in the environment description above.
6. When you writing code, you can also add some comments as your thought, like this:
```
# Here unnormalize the observations if a normalizer is provided
```
""".rstrip()

few_shot_hint = """

Few-shot hint: 
1. Ensure that the guidance function uses soft interpolation for targets, e.g., smoothly guiding the pen orientation towards soft goals over the trajectory horizon like `interpolated_angle = (1 - alpha) * current_obj_orien + alpha * desired_orien`. 
2. Use inner product to calculate the similarity between two orientations.
3. Use `self.scaling_factors` as an empty dictionary by default. If the scaling factor for any reward component does not exist, initialize it adaptively to make that first reward term in batch approximately 1 initially, except for the the dynamics reward (make it 0.2). 
"""

transfer_prompt = """

Example guidance function for 30-degree door opening task: 
```python
def guidance_fn(self, normed_obs, normed_actions, dyn_model=None, without_normalizer=False):
    import math
    # Guidance function for door opening task with the Adroit hand.
    # Args:
    #     normed_obs: Normalized observations tensor of shape (B, H, obs_dim)
    #     normed_actions: Normalized actions tensor of shape (B, H, act_dim)
    #     dyn_model: Optional dynamics model for consistency checking
    #     without_normalizer: Boolean indicating if normalization should be skipped
    # Returns:
    #     reward: Tensor of shape (B,) containing the guidance rewards
    
    batch_size, horizon, _ = normed_obs.shape

    # Get the unnormalized observations if normalizer is provided
    obs = normed_obs if without_normalizer else self.unnormalize(normed_obs, is_obs=True)

    # Extract relevant state information
    palm_pos = obs[:, :, 30:33]  # Palm position
    handle_pos = obs[:, :, 33:36]  # Door handle position
    door_hinge_angle = obs[:, :, 28:29]  # Door hinge angle

    # Define target door angle (30 degrees = π/6 radians)
    target_door_angle = torch.full_like(door_hinge_angle, math.pi / 6)

    # Calculate grasp mask for phase transition
    # Use distance between palm and handle to determine if hand is close enough
    grasp_threshold = 0.1
    grasp_dist = torch.norm(palm_pos - handle_pos, p=2, dim=2)
    grasp_mask = (grasp_dist < grasp_threshold).float()

    # Phase 1: Pre-interaction rewards
    # Calculate reaching reward - guide hand to door handle
    reaching_dist = torch.norm(palm_pos - handle_pos, p=2, dim=2)
    reaching_reward = -torch.mean(reaching_dist, dim=1)  # Average over horizon

    # Scale reaching reward if not already scaled
    if 'reaching' not in self.scaling_factors:
        # Initialize scaling to make initial reward approximately 12
        with torch.no_grad():
            initial_reaching = -reaching_reward[0].item()
            self.scaling_factors['reaching'] = 12.0 / (initial_reaching + 1e-8)
    reaching_reward = reaching_reward * self.scaling_factors['reaching']

    # Phase 2: Post-interaction rewards
    # Calculate door angle reward
    door_angle_diff = torch.norm(door_hinge_angle - target_door_angle, p=2, dim=2)
    door_reward = -torch.mean(door_angle_diff, dim=1)  # Average over horizon

    # Scale door reward if not already scaled
    if 'door' not in self.scaling_factors:
        # Initialize scaling to make initial reward approximately 30
        with torch.no_grad():
            initial_door = -door_reward[0].item()
            self.scaling_factors['door'] = 30.0 / (initial_door + 1e-8)
    door_reward = door_reward * self.scaling_factors['door']

    # Calculate velocity constraint reward to ensure smooth door movement
    door_velocity = (door_hinge_angle[:, 1:, 0] - door_hinge_angle[:, :-1, 0]) / self.dt
    velocity_reward = -torch.norm(door_velocity, p=2, dim=1)

    # Scale velocity reward if not already scaled
    if 'velocity' not in self.scaling_factors:
        with torch.no_grad():
            initial_velocity = -velocity_reward[0].item()
            self.scaling_factors['velocity'] = 12.0 / (initial_velocity + 1e-8)
    velocity_reward = velocity_reward * self.scaling_factors['velocity']

    # Add dynamics consistency reward if model is provided
    dyn_reward = torch.zeros_like(reaching_reward)
    if dyn_model is not None:
        dyn_reward = self.cal_dyn_reward(state=normed_obs, action=normed_actions)
        # Scale dynamics reward if not already scaled
        if 'dynamics' not in self.scaling_factors:
            with torch.no_grad():
                initial_dyn = dyn_reward[0].item()
                self.scaling_factors['dynamics'] = 1.2 / (initial_dyn + 1e-8)
        dyn_reward = dyn_reward * self.scaling_factors['dynamics']

    # Combine rewards using the grasp mask
    # Pre-interaction phase: only reaching reward
    # Post-interaction phase: door reward + velocity reward + dynamics reward
    total_reward = (1 - grasp_mask[:, 0]) * reaching_reward + \
                   grasp_mask[:, 0] * (door_reward + velocity_reward + dyn_reward)

    return total_reward
```

"""

classlike_prompt = intro + interaction_prompt + environment_description + additional_knowledge + zero_shot_hint + transfer_prompt

instruction = "Write a guidance function for a diffusion-based planner that helps the Adroit Shadow Hand rotate the pen to the desired target orientation. "

prompt = classlike_prompt.format(instruction=instruction)

pdb.set_trace()

HOPPER_PROMPT_CLASS = PromptTemplate(
    input_variables=["instruction"],
    template=classlike_prompt
)