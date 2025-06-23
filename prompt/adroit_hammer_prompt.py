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
    self.hammer : Hammer       # The Hammer object in the environment
    self.nail : Nail          # The Nail object in the environment
    self.dt : float           # The time between two actions, in seconds

    def get_obs(self) -> np.ndarray[(46,)]:
        # Returns the observation vector
        obs = np.concatenate([
            self.hand.get_joint_positions(),                      # Indices 0-25
            [self.nail.insertion_displacement],                   # Index 26
            self.hammer.get_qpos(),                               # Indices 27-32
            self.hand.palm.get_position(),                        # Indices 33-35
            self.hammer.get_position(),                           # Indices 36-38
            self.hammer.get_orientation(),                        # Indices 39-41
            self.nail.get_position(),                             # Indices 42-44
            [self.nail.force]                                     # Index 45
        ])
        return obs

class AdroitHand:
    self.arm : Arm             # The arm component of the hand
    self.wrist : Wrist         # The wrist component of the hand
    self.fingers : Fingers     # The fingers of the hand
    self.palm : Palm           # The palm of the hand

    def get_joint_positions(self) -> np.ndarray[(26,)]:
        # Returns the angular positions of all joints in the hand and arm
        return np.array([
            self.arm.rotation_x.angle,            # Index 0: ARRx
            self.arm.rotation_y.angle,            # Index 1: ARRy
            self.wrist.wrist_joint_1.angle,       # Index 2: WRJ1
            self.wrist.wrist_joint_0.angle,       # Index 3: WRJ0
            # Finger joints
            self.fingers.ffj3.angle,              # Index 4: FFJ3
            self.fingers.ffj2.angle,              # Index 5: FFJ2
            self.fingers.ffj1.angle,              # Index 6: FFJ1
            self.fingers.ffj0.angle,              # Index 7: FFJ0
            self.fingers.mfj3.angle,              # Index 8: MFJ3
            self.fingers.mfj2.angle,              # Index 9: MFJ2
            self.fingers.mfj1.angle,              # Index 10: MFJ1
            self.fingers.mfj0.angle,              # Index 11: MFJ0
            self.fingers.rfj3.angle,              # Index 12: RFJ3
            self.fingers.rfj2.angle,              # Index 13: RFJ2
            self.fingers.rfj1.angle,              # Index 14: RFJ1
            self.fingers.rfj0.angle,              # Index 15: RFJ0
            self.fingers.lfj4.angle,              # Index 16: LFJ4
            self.fingers.lfj3.angle,              # Index 17: LFJ3
            self.fingers.lfj2.angle,              # Index 18: LFJ2
            self.fingers.lfj1.angle,              # Index 19: LFJ1
            self.fingers.lfj0.angle,              # Index 20: LFJ0
            self.fingers.thj4.angle,              # Index 21: THJ4
            self.fingers.thj3.angle,              # Index 22: THJ3
            self.fingers.thj2.angle,              # Index 23: THJ2
            self.fingers.thj1.angle,              # Index 24: THJ1
            self.fingers.thj0.angle               # Index 25: THJ0
        ])

class Hammer:
    self.pose : ObjectPose         # The 3D position and orientation of the hammer
    self.velocity : ObjectVelocity # Linear and angular velocities of the hammer
    self.OBJTx : SlideJoint        # The slide joint along the x-axis
    self.OBJTy : SlideJoint        # The slide joint along the y-axis
    self.OBJTz : SlideJoint        # The slide joint along the z-axis
    self.OBJRx : RevoluteJoint     # The revolute joint around the x-axis
    self.OBJRy : RevoluteJoint     # The revolute joint around the y-axis
    self.OBJRz : RevoluteJoint     # The revolute joint around the z-axis

    def get_position(self) -> np.ndarray[(3,)]:
        # Returns the position of the hammer's center of mass in world coordinates
        return self.pose.position

    def get_orientation(self) -> np.ndarray[(3,)]:
        # Returns the relative rotation of the hammer with respect to x,y,z axes
        return self.pose.get_euler_angles()

    def get_qpos(self) -> np.ndarray[(6,)]:
        # Returns the joint positions of the hammer
        return np.array([self.OBJTx.position, self.OBJTy.position, self.OBJTz.position,
                            self.OBJRx.angle, self.OBJRy.angle, self.OBJRz.angle])

class Nail:
    self.pose : ObjectPose            # The 3D position of the nail
    self.insertion_displacement : float # Current insertion depth of the nail
    self.force : float                # Linear force exerted on the nail head

    def get_position(self) -> np.ndarray[(3,)]:
        # Returns the position of the nail in world coordinates
        return self.pose.position

class ObjectVelocity:
    self.linear : np.ndarray[(3,)]    # Linear velocity in x,y,z
    self.angular : np.ndarray[(3,)]   # Angular velocity around x,y,z axes

class ObjectPose:
    self.position : np.ndarray[(3,)]    # 3D position in world coordinates
    self.orientation : np.ndarray[(4,)]  # Quaternion orientation (w, x, y, z)

    def get_euler_angles(self) -> np.ndarray[(3,)]:
        # Returns the orientation as Euler angles (roll, pitch, yaw)
        return quaternion_to_euler(self.orientation)

Observation Index Mapping:
Index 0-25: Angular positions of the hand joints (in radians);
Index 26: Insertion displacement of nail (in meters) range from -0.01 to 0.09;
Index 27-32: Qpos of the hammer joints (in meters and radians);
Index 33-35: Position of the center of the palm in x,y,z (in meters);
Index 36-38: Position of the hammer's center of mass in x,y,z (in meters);
Index 39-41: Relative rotation of hammer's center of mass w.r.t x,y,z axes (in radians);
Index 42-44: Position of the nail in x,y,z (in meters);
Index 45: Linear force exerted on the head of the nail (in Newtons) range from -1.0 to 1.0.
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
5. Take care of variables' type, never use functions or variables not provided. Ensure that all operations are compatible with PyTorch tensors and the function is differentiable. Do not use any absolute value operation and inplace operations, e.g. `x += 1`, `x[0] = 1`, using `x = x + 1` instead. 
6. Pay attention to the physical meaning of each dimension in the observation and action data as explained in the environment description above.
7. When you writing code, you can also add some comments as your thought, like this:
```
# Here unnormalize the observations if a normalizer is provided
# Here use `torch.norm` to compute the L2 distance between the current and target angles for the door hinge
# Here cauculate the grasp mask for the pre-interaction phase
```
""".rstrip()

few_shot_hint = """

Few-shot hint: 
1. Use nail insertion displacement (range from -0.01 No Drive to 0.09 Full Drive) as a measure of nail insertion degree.
2. Constraint both the hammer qpos changes and the hammer position & rotation changes (pos+rot as 1 item) to avoid abrupt movements.
3. Use `self.scaling_factors` as an empty dictionary by default. If the scaling factor for any reward component does not exist, initialize it adaptively to make that first reward term in batch approximately 6 initially, except for the hammer qpos change constraint reward (make the reward 12) and the dynamics reward (make it 0.3).
"""

classlike_prompt = intro + interaction_prompt + environment_description + additional_knowledge + zero_shot_hint + few_shot_hint

instruction = "Write a guidance function for a diffusion-based planner that helps the Adroit Shadow Hand grasp the hammer and only drive half nail into the board. "

prompt = classlike_prompt.format(instruction=instruction)

pdb.set_trace()

HOPPER_PROMPT_CLASS = PromptTemplate(
    input_variables=["instruction"],
    template=classlike_prompt
)