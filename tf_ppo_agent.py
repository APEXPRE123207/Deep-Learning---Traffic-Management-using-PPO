import os
import sys
import numpy as np
os.environ.setdefault('TF_USE_LEGACY_KERAS', '1')
os.environ.setdefault('WRAPT_DISABLE_EXTENSIONS', 'true')
try:
    import tensorflow as tf
    import tf_agents
    from tf_agents.agents.ppo import ppo_clip_agent
    from tf_agents.networks import actor_distribution_network, value_network
    from tf_agents.policies import policy_saver
    from tf_agents.utils import common
    from tf_agents.trajectories import time_step as ts
    TF_AGENTS_AVAILABLE = True
except ImportError:
    TF_AGENTS_AVAILABLE = False

class TFTrafficPPOAgent:

    def __init__(self, time_step_spec, action_spec, learning_rate: float=0.0003, gamma: float=0.99, gae_lambda: float=0.95, clip_eps: float=0.2, entropy_coef: float=0.02, value_coef: float=0.5, n_epochs: int=6, fc_layer_params: tuple=(256, 128), checkpoint_dir: str='models/tfagents/checkpoints', policy_dir: str='models/tfagents/policy'):
        if not TF_AGENTS_AVAILABLE:
            raise ImportError('TF-Agents or TensorFlow is not installed. Please activate your conda environment with tf-agents (see environment.yml).')
        self.time_step_spec = time_step_spec
        self.action_spec = action_spec
        self.learning_rate = learning_rate
        self.checkpoint_dir = checkpoint_dir
        self.policy_dir = policy_dir
        self.actor_net = actor_distribution_network.ActorDistributionNetwork(input_tensor_spec=time_step_spec.observation, output_tensor_spec=action_spec, fc_layer_params=fc_layer_params, activation_fn=tf.keras.activations.relu)
        self.value_net = value_network.ValueNetwork(input_tensor_spec=time_step_spec.observation, fc_layer_params=fc_layer_params, activation_fn=tf.keras.activations.relu)
        self.global_step = tf.compat.v1.train.get_or_create_global_step()
        try:
            self.optimizer = tf.keras.optimizers.legacy.Adam(learning_rate=learning_rate, epsilon=1e-05)
        except AttributeError:
            self.optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate, epsilon=1e-05)
        self.agent = ppo_clip_agent.PPOClipAgent(time_step_spec=time_step_spec, action_spec=action_spec, optimizer=self.optimizer, actor_net=self.actor_net, value_net=self.value_net, importance_ratio_clipping=clip_eps, lambda_value=gae_lambda, discount_factor=gamma, entropy_regularization=entropy_coef, value_pred_loss_coef=value_coef, num_epochs=n_epochs, use_gae=True, use_td_lambda_return=False, normalize_rewards=False, normalize_observations=False, compute_value_and_advantage_in_train=True, train_step_counter=self.global_step)
        self.agent.initialize()
        self.collect_policy = self.agent.collect_policy
        self.eval_policy = self.agent.policy
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.checkpointer = common.Checkpointer(ckpt_dir=checkpoint_dir, max_to_keep=5, agent=self.agent, policy=self.agent.policy, global_step=self.global_step)

    def select_action(self, time_step, greedy: bool=False) -> np.ndarray:
        policy = self.eval_policy if greedy else self.collect_policy
        action_step = policy.action(time_step)
        action = action_step.action
        if isinstance(action, (tuple, list)):
            action_list = []
            for a in action:
                if hasattr(a, 'numpy'):
                    val = a.numpy()
                    action_list.append(int(val.item() if np.ndim(val) == 0 else val[0]))
                else:
                    action_list.append(int(a))
            action_arr = np.array(action_list, dtype=np.int32)
        elif hasattr(action, 'numpy'):
            action_arr = np.asarray(action.numpy(), dtype=np.int32).flatten()
        else:
            action_arr = np.asarray(action, dtype=np.int32).flatten()
        return action_arr

    def save_checkpoint(self) -> str:
        save_path = self.checkpointer.save(self.global_step)
        print(f'[TF-Agents PPO] Checkpoint saved at step {self.global_step.numpy()} -> {self.checkpoint_dir}')
        return save_path

    def restore_checkpoint(self) -> bool:
        status = self.checkpointer.initialize_or_restore()
        if os.path.exists(os.path.join(self.checkpoint_dir, 'checkpoint')):
            print(f'[TF-Agents PPO] Restored checkpoint from step {self.global_step.numpy()}')
            return True
        else:
            print('[TF-Agents PPO] No checkpoint found to restore, initialized fresh weights.')
            return False

    def export_policy(self, export_dir: str=None):
        target_dir = export_dir or self.policy_dir
        os.makedirs(target_dir, exist_ok=True)
        saver = policy_saver.PolicySaver(self.eval_policy, batch_size=None)
        saver.save(target_dir)
        print(f'[TF-Agents PPO] Inference policy exported -> {target_dir}')

    @staticmethod
    def load_exported_policy(export_dir: str='models/tfagents/policy'):
        if not os.path.exists(export_dir):
            raise FileNotFoundError(f"Exported policy directory '{export_dir}' not found. Run 'python train_tfagents.py' to train and export a policy.")
        return tf.saved_model.load(export_dir)
