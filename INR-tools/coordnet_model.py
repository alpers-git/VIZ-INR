"""Faithful copy of the CoordNet (sine) architecture from
TVCG23-CoordNet/Code/model.py — the 4D scalar-field variant CoordNet(4,1,...).

Kept byte-for-byte equivalent so the trained state_dict maps cleanly onto the
renderer exporter. Only the sine path is reproduced (the one used for
spatial/temporal/super-spatial scalar applications).
"""
import numpy as np
import torch
from torch import nn


class Sine(nn.Module):
    def forward(self, x):
        return torch.sin(30 * x)


class SineLayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True,
                 is_first=False, omega_0=30):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.init_weights()

    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.in_features,
                                             1 / self.in_features)
            else:
                self.linear.weight.uniform_(-np.sqrt(6 / self.in_features) / self.omega_0,
                                             np.sqrt(6 / self.in_features) / self.omega_0)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))


class ResBlock(nn.Module):
    def __init__(self, in_features, out_features, nonlinearity='sine'):
        super().__init__()
        self.net = [SineLayer(in_features, out_features),
                    SineLayer(out_features, out_features)]
        self.flag = (in_features != out_features)
        if self.flag:
            self.transform = SineLayer(in_features, out_features)
        self.net = nn.Sequential(*self.net)

    def forward(self, features):
        outputs = self.net(features)
        if self.flag:
            features = self.transform(features)
        return 0.5 * (outputs + features)


class CoordNet(nn.Module):
    def __init__(self, in_features, out_features, init_features=64, num_res=10):
        super().__init__()
        self.num_res = num_res
        self.net = [ResBlock(in_features, init_features),
                    ResBlock(init_features, 2 * init_features),
                    ResBlock(2 * init_features, 4 * init_features)]
        for _ in range(num_res):
            self.net.append(ResBlock(4 * init_features, 4 * init_features))
        self.net.append(ResBlock(4 * init_features, out_features))
        self.net = nn.Sequential(*self.net)

    def forward(self, coords):
        return self.net(coords)
