"""Small image and status encoders; recurrent PPO supplies memory."""
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class DoomFeatures(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=160)
        self.image = nn.Sequential(
            nn.Conv2d(observation_space["screen"].shape[0], 16, 5, stride=2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2), nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(),
            nn.Linear(64 * 3 * 3, 128), nn.ReLU(),
        )
        self.status = nn.Sequential(
            nn.Linear(observation_space["status"].shape[0], 32), nn.ReLU())

    def forward(self, observations):
        return torch.cat((self.image(observations["screen"]),
                          self.status(observations["status"])), dim=1)
