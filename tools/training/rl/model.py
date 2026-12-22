"""Policy/value network of the RL Bot (training form, with BatchNorm).

Architecture (design section 2.4), fully convolutional so the same weights run on any board size:

- stem: 3x3 conv 9 -> C, BatchNorm, ReLU
- res-block x B: conv, BN, ReLU, conv, BN, add input, ReLU
- policy head: 1x1 conv C -> 1 gives one logit per point; the pass logit is a dense C -> 1 over the
  global average of the trunk output
- value head: concat(global mean, global max) (2C) -> dense H, ReLU -> dense 1 -> tanh

BatchNorm is folded into the convolutions at export time (see export.py), so the browser network has
only conv, ReLU, add and dense layers.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

STEM_INPUT_PLANES = 9
MAX_CHANNELS = 32
MAX_BLOCKS = 4
MAX_VALUE_HIDDEN = 64
BN_EPS = 1e-5


class ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels, eps=BN_EPS)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels, eps=BN_EPS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return torch.relu(y + x)


class PolicyValueNet(nn.Module):
    """Input `[B, 9, N, N]`; returns `(logits [B, N, N], pass_logit [B], value [B])`."""

    def __init__(self, channels: int = 32, blocks: int = 4, hidden: int = 32) -> None:
        super().__init__()
        if not 1 <= channels <= MAX_CHANNELS:
            raise ValueError(f"channels must be in 1..{MAX_CHANNELS}, got {channels}")
        if not 0 <= blocks <= MAX_BLOCKS:
            raise ValueError(f"blocks must be in 0..{MAX_BLOCKS}, got {blocks}")
        if not 1 <= hidden <= MAX_VALUE_HIDDEN:
            raise ValueError(f"hidden must be in 1..{MAX_VALUE_HIDDEN}, got {hidden}")
        self.channels = channels
        self.blocks_count = blocks
        self.hidden = hidden
        self.stem = nn.Conv2d(STEM_INPUT_PLANES, channels, 3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(channels, eps=BN_EPS)
        self.blocks = nn.ModuleList(ResBlock(channels) for _ in range(blocks))
        self.policy_conv = nn.Conv2d(channels, 1, 1, bias=True)
        self.pass_fc = nn.Linear(channels, 1)
        self.value_fc1 = nn.Linear(2 * channels, hidden)
        self.value_fc2 = nn.Linear(hidden, 1)

    def trunk(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.stem_bn(self.stem(x)))
        for block in self.blocks:
            x = block(x)
        return x

    def forward(
        self, x: torch.Tensor, with_value: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        t = self.trunk(x)
        logits = self.policy_conv(t).squeeze(1)
        mean = t.mean(dim=(2, 3))
        pass_logit = self.pass_fc(mean).squeeze(1)
        if not with_value:
            return logits, pass_logit, None
        mx = t.amax(dim=(2, 3))
        h = torch.relu(self.value_fc1(torch.cat([mean, mx], dim=1)))
        value = torch.tanh(self.value_fc2(h)).squeeze(1)
        return logits, pass_logit, value

    def layer_specs(self) -> list[dict[str, Any]]:
        """Manifest `layers` list for this architecture."""
        c = self.channels
        layers: list[dict[str, Any]] = [{"kind": "stem", "kernel": 3, "in": STEM_INPUT_PLANES, "out": c}]
        layers += [{"kind": "res-block", "kernel": 3, "channels": c} for _ in range(self.blocks_count)]
        layers.append({"kind": "policy-head", "kernel": 1, "in": c})
        layers.append({"kind": "value-head", "in": c, "hidden": self.hidden})
        return layers
