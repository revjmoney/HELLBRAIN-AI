"""Recurrent policy with consistent scenario constraints during training and play."""
import torch
from sb3_contrib.common.recurrent.policies import RecurrentMultiInputActorCriticPolicy


class DoomPolicy(RecurrentMultiInputActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        allowed = torch.ones((2, self.action_space.n), dtype=torch.bool)
        allowed[0] = False
        allowed[0, [1, 2, 5]] = True  # Basic: strafe/aim/fire.
        allowed[1] = False
        allowed[1, [3, 4, 5, 9, 10, 16]] = True  # Defense: turn/fire/wait.
        self.register_buffer("early_task_actions", allowed)
        self._action_mask = None

    def _set_mask(self, obs):
        status = obs["status"]
        mask = torch.ones((status.shape[0], self.action_space.n),
                          device=status.device, dtype=torch.bool)
        for task in range(2):
            selected = status[:, -6+task] > 0.5
            mask[selected] = self.early_task_actions[task]
        self._action_mask = mask

    def extract_features(self, obs, features_extractor=None):
        self._set_mask(obs)
        return super().extract_features(obs, features_extractor)

    def get_distribution(self, obs, lstm_states, episode_starts):
        # Recurrent SB3 bypasses ActorCriticPolicy.extract_features in this path.
        self._set_mask(obs)
        return super().get_distribution(obs, lstm_states, episode_starts)

    def _get_action_dist_from_latent(self, latent_pi):
        logits = self.action_net(latent_pi)
        if self._action_mask is not None:
            logits = logits.masked_fill(~self._action_mask, -1e8)
        return self.action_dist.proba_distribution(action_logits=logits)
