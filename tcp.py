"""Differentiable A0912 pinch-site pose using MuJoCo's reference joint axes."""

import mujoco as mj
import torch
from torch import nn

# Last approach command through the last grasp command, zero-based.
GRASP = {218: slice(39, 59), 289: slice(57, 77)}


class PinchFK(nn.Module):
    def __init__(self, model):
        super().__init__()
        d = mj.MjData(model)
        mj.mj_forward(model, d)
        for name, values in (
            ("axes", d.xaxis[:6]),
            ("origins", d.xanchor[:6]),
            ("home", d.site("pinch").xpos),
            ("home_rot", d.site("pinch").xmat.reshape(3, 3)),
            ("reference", model.qpos0[:6]),
        ):
            self.register_buffer(name, torch.tensor(values))

    def forward(self, q):
        # Apply world-frame rotations from the wrist back to the base.
        theta = q - self.reference
        point = self.home.expand_as(q[..., :3])
        for j in reversed(range(6)):
            offset = point - self.origins[j]
            axis = self.axes[j].expand_as(offset)
            angle = theta[..., j : j + 1]
            tangent = torch.linalg.cross(axis, offset)
            point = (
                point
                + angle.sin() * tangent
                + (1 - angle.cos()) * torch.linalg.cross(axis, tangent)
            )
        return point

    def grasp_mm(self, commands, length):
        q = commands.transpose(1, 2).flatten(0, 1)[GRASP[length], :, :6]
        return self(q) * 1000

    def rotation(self, q):
        # Rotate all three reference basis vectors in world coordinates.
        rows = self.home_rot.T.expand(*q.shape[:-1], 3, 3)
        for j in reversed(range(6)):
            axis = self.axes[j].expand_as(rows)
            a = (q[..., j] - self.reference[j])[..., None, None]
            t = torch.linalg.cross(axis, rows)
            rows = rows + a.sin() * t + (1 - a.cos()) * torch.linalg.cross(axis, t)
        return rows.transpose(-1, -2)

    def grasp_angle(self, pred, target, length):
        def frame(commands):
            return self.rotation(
                commands.transpose(1, 2).flatten(0, 1)[GRASP[length], :, :6]
            )

        return rotation_angle(frame(pred), frame(target))


def rotation_angle(pred, target):
    """Shortest relative SO(3) angle in radians, with no Euler wraparound."""
    rel = pred.transpose(-1, -2) @ target
    skew = rel - rel.transpose(-1, -2)
    sine = torch.linalg.vector_norm(skew[..., [2, 0, 1], [1, 2, 0]], dim=-1)
    cosine = rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1
    return torch.atan2(sine, cosine)
