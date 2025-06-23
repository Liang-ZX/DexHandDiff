import pdb

from langchain.prompts import PromptTemplate

intro = """You are an expert in robotics, diffusion model, reinforcement learning, and code generation.
We are going to use an Adroit Shadow Hand to complete given tasks. The action space of the robot is a normalized `Box(-1.0, 1.0, (28,), float32)`. 

Now I want you to help me write a guidance function for a diffusion-based planner. 
1. The guidance function is used to steer the sampling process toward desired outcomes during the reverse diffusion process. 
2. The guidance function should be differentiable, which computes a scalar reward indicating how well each intermediate trajectory aligns with the task objectives.
"""

interaction_prompt = """

In manipulation tasks involving interaction with an object, such as opening a door, hammer striking, note that we cannot directly control the object's state. Thus, the guidance function should consider a two-phase approach:
Phase 1 (Pre-Interaction Phase): The guidance function should focus solely on guiding the hand's state to align with the object's handle or interaction point.
Phase 2 (Post-Interaction Phase): Once the hand is in contact with the object, the guidance function should aim to move the object towards achieving the task goal. During this phase, the guidance function typically include the following components (some part is optional, so only include them if really necessary):
1. difference between the current state of the object and its goal state
2. dynamics constraints to ensure the interactions between the hand and the object are physically plausible
3. regularization of the object's state change (e.g., limiting the hinge state change of a door to avoid abrupt movements).
4. [optional] extra constraint of the target object, which is often implied by the task instruction
5. [optional] extra constraint of the robot, which is often implied by the task instruction
...
"""

environment_description = """

Environment Description:
class BaseEnv(gym.Env):
    self.hand : AdroitHand     # The Adroit Shadow Hand used in the environment
    self.door : Door           # The Door object in the environment
    self.dt : float            # The time between two actions, in seconds

    def get_obs(self) -> np.ndarray[(30,)]:
        # Returns the observation vector
        obs = np.concatenate([
            self.hand.get_joint_positions(),                      # Indices 0-27
            [self.door.hinge.angle],                              # Index 28
            [self.door.latch.angle],                              # Index 29
            self.hand.palm.get_position()                         # Indices 30-32
            self.door.handle.get_position()                       # Indices 33-35
        ])
        return obs

class AdroitHand:
    self.arm : Arm             # The arm component of the hand
    self.wrist : Wrist         # The wrist component of the hand
    self.fingers : Fingers     # The fingers of the hand
    self.palm : Palm           # The palm of the hand

    def get_joint_positions(self) -> np.ndarray[(28,)]:
        # Returns the angular positions of all joints in the hand and arm
        return np.array([
            self.arm.translation_z.position,       # Index 0: ARTz
            self.arm.rotation_x.angle,            # Index 1: ARRx
            self.arm.rotation_y.angle,            # Index 2: ARRy
            self.arm.rotation_z.angle,            # Index 3: ARRz
            self.wrist.wrist_joint_1.angle,       # Index 4: WRJ1
            self.wrist.wrist_joint_0.angle,       # Index 5: WRJ0
            # Finger joints
            self.fingers.ffj3.angle,              # Index 6: FFJ3
            self.fingers.ffj2.angle,              # Index 7: FFJ2
            self.fingers.ffj1.angle,              # Index 8: FFJ1
            self.fingers.ffj0.angle,              # Index 9: FFJ0
            self.fingers.mfj3.angle,              # Index 10: MFJ3
            self.fingers.mfj2.angle,              # Index 11: MFJ2
            self.fingers.mfj1.angle,              # Index 12: MFJ1
            self.fingers.mfj0.angle,              # Index 13: MFJ0
            self.fingers.rfj3.angle,              # Index 14: RFJ3
            self.fingers.rfj2.angle,              # Index 15: RFJ2
            self.fingers.rfj1.angle,              # Index 16: RFJ1
            self.fingers.rfj0.angle,              # Index 17: RFJ0
            self.fingers.lfj4.angle,              # Index 18: LFJ4
            self.fingers.lfj3.angle,              # Index 19: LFJ3
            self.fingers.lfj2.angle,              # Index 20: LFJ2
            self.fingers.lfj1.angle,              # Index 21: LFJ1
            self.fingers.lfj0.angle,              # Index 22: LFJ0
            self.fingers.thj4.angle,              # Index 23: THJ4
            self.fingers.thj3.angle,              # Index 24: THJ3
            self.fingers.thj2.angle,              # Index 25: THJ2
            self.fingers.thj1.angle,              # Index 26: THJ1
            self.fingers.thj0.angle               # Index 27: THJ0
        ])

class Arm:
    self.translation_z : SlideJoint  # ARTz
    self.rotation_x : HingeJoint     # ARRx
    self.rotation_y : HingeJoint     # ARRy
    self.rotation_z : HingeJoint     # ARRz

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

class Door:
    self.latch : HingeJoint        # The latch joint of the door
    self.hinge : HingeJoint        # The hinge joint of the door
    self.handle : Handle           # The handle of the door

class Handle:
    self.pose : ObjectPose         # The 3D position and orientation of the handle

    def get_position(self) -> np.ndarray[(3,)]:
        # Returns the position of the handle in world coordinates
        return self.pose.position

class HingeJoint:
    self.angle : float                 # Joint angle in radians
    self.angular_velocity : float      # Joint angular velocity in radians per second

class SlideJoint:
    self.position : float              # Position along the slide in meters
    self.velocity : float              # Velocity along the slide in meters per second

class ObjectPose:
    self.position : np.ndarray[(3,)]    # 3D position in world coordinates
    self.orientation : np.ndarray[(4,)] # Quaternion orientation (w, x, y, z)

Observation Index Mapping:
Index 0: Linear translation of the full arm towards the door (self.hand.arm.translation_z.position);
Index 1-27: Angular positions of the hand and arm joints (as per the joint order above);
Index 28: Angular position of the door hinge (self.door.hinge.angle);
Index 29: Angular position of the door latch (self.door.latch.angle);
Index 30-32: Position of the center of the palm in x, y, z (self.hand.palm.get_position());
Index 33-35: Position of the handle of the door in x, y, z (self.door.handle.get_position()).
"""

additional_knowledge = """

Additional knowledge:
1. All angles are expressed in radians.
2. The input `normed_obs` is a tensor with shape (B, H, obs_dim), `normed_actions` is a tensor with shape (B, H, act_dim), where B is the batch size, H is the horizon length. The normed_obs is gotten from `normed_obs = get_obs()`.
3. If you need to match the observations or actions to some explicit value and if not without_normalizer, you should unnormalize them using `self.unnormalize(normed_obs, is_obs=True)`.
4. If `dyn_model` is provided, please call `self.cal_dyn_reward(state=normed_obs, action=normed_actions)` to calculates the reward for dynamics inconsistency (a scalar value) between generated states and actions. Only consider it in phase 2. Pay attention the input should be normed_obs and normed_actions before unnormalizing them.
5. Use L2 distance via `torch.norm(,p=2)` to calculate all the difference instead of mse loss or `torch.abs`.
6. The transition between Phase 1 and Phase 2 by using a grasp mask to determine if the hand has successfully grasped the object. Use a condition like `mask = torch.norm(palm_pos[:, 0, :] - handle_pos[:, 0, :], p=2, dim=1) < 0.1` to switch from guiding only the hand to guiding both the hand and the object.
"""

zero_shot_hint = """

You are allowed to use any existing Python package if applicable, but only use them when absolutely necessary. Please import the required packages at the beginning of the function. 

I want it to fulfill the following task: {instruction}
1. Please think step by step and explain what it means in the context of this environment;
2. Then write a differentiable guidance function that guides the planner to generate actions smoothly based on the current normed state and action, with the function prototype as `def guidance_fn(self, normed_obs, normed_actions, dyn_model=None, without_normalizer=False)`. The function should return the `reward` as a torch.Tensor of shape `(B,)`;
3. Make sure the guidance aligns with the two phases: In Phase 1, only calculate a pre-grasp reward to guide the hand closer to the object. In Phase 2, guide both the object toward the final task goal. Ensure object velocity constraints are applied to regulate object state changes.
4. All the reward including the goal achieving reward should be across all horizon steps. For some term, use `torch.mean()` to accumulate reward over the horizon. For terms where the last dimension is 1 (such as angles), we should use torch.squeeze to remove that dimension before calculating the norm at dimension 1, rather than dimension 2.
5. Use `self.scaling_factors` as an empty dictionary by default. If the scaling factor for any reward component does not exist, initialize it adaptively to make that first reward term in batch approximately 12 initially, except for the goal-achieving reward (make the reward 30) and the dynamics reward (make it 1.2).
6. Take care of variables' type, never use functions or variables not provided. Ensure that all operations are compatible with PyTorch tensors and the function is differentiable. Do not use any absolute value operation and inplace operations, e.g. `x += 1`, `x[0] = 1`, using `x = x + 1` instead. 
7. Pay attention to the physical meaning of each dimension in the observation and action data as explained in the environment description above.
8. When you writing code, you can also add some comments as your thought, like this:
```
# Here unnormalize the observations if a normalizer is provided
# Here use `torch.norm` to compute the L2 distance between the current and target angles for the door hinge
# Here cauculate the grasp mask for the pre-interaction phase
```
""".rstrip()

few_shot_hint = """

Few-shot hint: 
1. Ensure that the guidance function uses soft interpolation for targets, e.g., smoothly guiding the door hinge angle towards soft goals over the trajectory horizon like `interpolated_angle = (1 - alpha) * current_angle + alpha * target_angle`. 
"""

classlike_prompt = intro + interaction_prompt + environment_description + additional_knowledge + zero_shot_hint + few_shot_hint

instruction = "Write a guidance function for a diffusion-based planner that helps the Adroit Shadow Hand open the " \
              "door to 30 degrees (pi/6 radians). "

prompt = classlike_prompt.format(instruction=instruction)

pdb.set_trace()

HOPPER_PROMPT_CLASS = PromptTemplate(
    input_variables=["instruction"],
    template=classlike_prompt
)