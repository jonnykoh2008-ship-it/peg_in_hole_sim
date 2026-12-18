"""Compact ACT variant with the same time-indexed normalization and RGB features as BC."""

import torch
from torch import nn

from pih.learning.dataset import CHUNK
from pih.learning.policy import Encoder


class ACT(nn.Module):
    def __init__(self, lengths):
        super().__init__()
        self.lengths = lengths
        self.encoder = Encoder()
        self.gate = nn.Linear(18, len(lengths))
        self.blocks = max((n + CHUNK - 1) // CHUNK for n in lengths)
        shape = (len(lengths), self.blocks)
        self.register_buffer("offset", torch.zeros(*shape, CHUNK, 7))
        self.register_buffer("scale", torch.ones_like(self.offset))
        self.register_buffer("joint_mean", torch.zeros(*shape, 7))
        d = 32
        self.visual = nn.Linear(18, d)
        self.robot = nn.Linear(7, d)
        self.action = nn.Linear(7, d)
        self.context = nn.Parameter(torch.randn(4, d) * 0.1)
        self.time = nn.Parameter(torch.randn(*shape, d) * 0.1)
        self.queries = nn.Parameter(torch.randn(CHUNK, d) * 0.1)
        self.posterior = nn.TransformerEncoderLayer(
            d, 4, 64, dropout=0, batch_first=True
        )
        self.stats = nn.Linear(d, 16)
        self.latent = nn.Linear(8, d)
        self.decoder = nn.TransformerDecoderLayer(d, 4, 64, dropout=0, batch_first=True)
        self.head = nn.Parameter(torch.randn(*shape, d, 7) * 0.01)

    def decode(self, images, q, route, block, target=None, valid=None):
        t, b = q.shape[:2]
        visual = self.visual(self.encoder(images))
        robot = self.robot((q - self.joint_mean[route, block, None]).clamp(-1, 1))
        kl = robot.new_zeros(())
        if target is None:
            z = robot.new_zeros((t, b, 8))
        else:
            # The posterior sees the demonstration only during training.
            tokens = torch.cat(
                [robot.unsqueeze(2), self.action(target) + self.queries], dim=2
            )
            mask = torch.cat([torch.ones_like(valid[:, :, :1]), valid], dim=2)
            cls = self.posterior(
                tokens.flatten(0, 1), src_key_padding_mask=~mask.flatten(0, 1)
            )[:, 0]
            mu, logvar = self.stats(cls).chunk(2, -1)
            kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(-1).mean()
            z = (mu + torch.randn_like(mu) * (0.5 * logvar).exp()).reshape(t, b, -1)
        memory = (
            torch.stack(
                [visual[:1].expand_as(visual), visual, robot, self.latent(z)], 2
            )
            + self.context
        )
        queries = self.queries + self.time[route, block, None, None, :]
        decoded = self.decoder(
            queries.expand(-1, b, -1, -1).flatten(0, 1), memory.flatten(0, 1)
        )
        residual = torch.bmm(decoded.reshape(t, b * CHUNK, -1), self.head[route, block])
        return residual.reshape(t, b, CHUNK, 7), kl

    def forward(self, images, q, route, block):
        delta, _ = self.decode(images, q, route, block)
        return self.offset[route, block, None] + delta * self.scale[route, block, None]
