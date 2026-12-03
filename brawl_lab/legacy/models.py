from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Categorical


class PortableAdaptivePool(nn.AdaptiveAvgPool2d):
    """Exact adaptive-average bins on MPS, which rejects nondivisible sizes."""
    def forward(self, image):
        if image.device.type != "mps":
            return super().forward(image)
        height, width = image.shape[-2:]
        rows, columns = self.output_size
        return torch.stack([torch.stack([
            image[:, :, i*height//rows:((i+1)*height+rows-1)//rows,
                         j*width//columns:((j+1)*width+columns-1)//columns].mean((-2,-1))
            for j in range(columns)], -1) for i in range(rows)], -2)


class Encoder(nn.Module):
    def __init__(self, channels, output=128):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(channels, 24, 5, 2), nn.ReLU(),
            nn.Conv2d(24, 48, 3, 2), nn.ReLU(), nn.Conv2d(48, 64, 3, 2), nn.ReLU(),
            PortableAdaptivePool((3, 4)), nn.Flatten(), nn.Linear(64*3*4, output), nn.ReLU())

    def forward(self, image):
        return self.layers(image.float() / 255 if image.dtype == torch.uint8 else image)


class Policy(nn.Module):
    """CNN on four frames, with an explicit player identity. No privileged game state."""
    def __init__(self, actions):
        super().__init__()
        self.encoder = Encoder(12)
        self.body = nn.Sequential(nn.Linear(130, 128), nn.Tanh())
        self.actor, self.critic = nn.Linear(128, actions), nn.Linear(128, 1)

    def forward(self, pixels, player):
        role = nn.functional.one_hot(player.long(), 2).float()
        hidden = self.body(torch.cat([self.encoder(pixels), role], -1))
        return Categorical(logits=self.actor(hidden)), self.critic(hidden).squeeze(-1)


class WorldModel(nn.Module):
    """Small action-conditioned recurrent predictor, separate from the policy."""
    def __init__(self, actions):
        super().__init__()
        self.actions = actions
        self.encoder = Encoder(3)
        self.initial = nn.Sequential(nn.Linear(128*4, 128), nn.Tanh())
        self.memory = nn.GRUCell(128 + actions*2 + 1, 128)
        self.decode = nn.Sequential(nn.Linear(128, 32*9*16), nn.Unflatten(1, (32, 9, 16)),
            nn.ConvTranspose2d(32, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 4, 2, 1), nn.Sigmoid())
        self.events = nn.Linear(128, 2)  # player-1 reward and termination logit

    def forward(self, history, actions, elapsed, hidden=None):
        if history.dtype == torch.uint8:
            history = history.float() / 255
        if hidden is None:
            encodings = [self.encoder(history[:, i:i+3]) for i in range(0, 12, 3)]
            hidden = self.initial(torch.cat(encodings, -1))
        control = nn.functional.one_hot(actions.long(), self.actions).flatten(1).float()
        inputs = torch.cat([self.encoder(history[:, -3:]), control, elapsed[:, None].clamp(0, 10)], -1)
        hidden = self.memory(inputs, hidden)
        event = self.events(hidden)
        return self.decode(hidden), event[:, 0], event[:, 1], hidden

