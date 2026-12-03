# Brawl Lab vocabulary

Our shared language for learning an action policy from game observations, recorded controls, and outcomes. World-model terms describe possible later extensions.

## Experience

**Observation**: Information available to the agent at a particular time, such as a rendered frame. An observation may hide parts of the true game state.

**State**: The environment's underlying configuration, including positions, velocities, damage, cooldowns, and other variables that determine what can happen next.

**Action**: A control command applied for a specified interval, possibly combining several buttons. A zero-input action is different from an unknown action.

**Trajectory**: A time-ordered sequence of observations, actions, and available outcomes. A trajectory can cover an entire episode or only a fragment.

**Episode**: One bounded interaction, usually a complete match from reset to termination.

**Action-labelled gameplay trajectory**: Gameplay observations paired with the controls that produced the subsequent observations, with explicit timing and player identity.
_Avoid_: Keyframes, annotated video (when inputs are absent)

**Replay**: A game's recording of match events or input commands that can potentially reconstruct play in a compatible game version. It is not necessarily a video or a ready-to-train dataset.

**Keyframe**: A video frame encoded independently of other frames, or a selected representative frame. It does not imply keyboard input annotations.

**Action chunk**: A sequence of future controls emitted in one policy decision. The game can apply those controls more frequently than the policy replans.

## Models

**Policy (actor)**: A rule or learned model that maps available information to an action or a distribution over actions.

**World model**: A learned model of how the environment changes under actions. It may predict pixels, latent states, rewards, or termination.

**Reward function**: The rule that assigns a scalar score to outcomes or transitions. It defines the objective rather than the environment's physical dynamics.

**Reward model**: A learned predictor of reward. It is optional when rewards can be computed directly and may be a head within the world model rather than a separate network.

**Value function (critic)**: An estimate of expected cumulative future reward under a policy. It scores longer-term prospects rather than only the next event.

**Latent state**: A learned compact representation of relevant information from observation history, including information not visible in a single frame.

**RSSM**: A recurrent state-space model combining recurrent memory with stochastic latent variables for modelling partially observed dynamics.

## Learning and acting

**Behavior cloning**: Supervised learning of a policy from observed actions in demonstrations. Good imitation does not by itself establish reward optimization.

**Reinforcement learning**: Learning a policy to maximize expected cumulative reward through experience.

**Offline RL**: Reinforcement learning from a fixed collection of past experience, without gathering new interactions during training. It differs from merely imitating recorded actions.

**Model-based RL**: Reinforcement learning that uses an environment model to support policy learning or action selection.

**Planning**: Comparing possible future action sequences to choose what to execute. It can use a learned world model without updating policy weights.

**Imagined rollout**: A sequence of transitions predicted by a world model, rather than observed in the real game.

**Policy improvement in imagination**: Updating an actor and critic using imagined rollouts, with reward and continuation predictions. This is distinct from using a fixed policy to propose branches at inference time.

**Self-play**: Learning through games against other versions of the learning agent, often with a population or history of opponents.

**Ablation**: A controlled comparison that changes one component or capability to measure its contribution.

## Timing

**Simulation rate**: How frequently the game advances its internal dynamics.

**Capture rate**: How frequently observations are acquired. It can differ from simulation rate and encoded video playback rate.

**Control rate**: How frequently the system submits or updates applied actions.

**Decision rate**: How frequently the policy chooses a new action or action chunk. It is constrained by observation age, inference time, and control scheduling.
