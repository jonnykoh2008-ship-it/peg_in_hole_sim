"""Sensorless contact sensing for a position-servoed arm without wrist F/T.

The estimate uses only quantities a real A0912 controller exposes: joint
angles, joint velocities and motor effort (here `actuator_force`, the analog
of current times torque constant). The true contact force is provided
separately for validating the estimator and must never feed a controller.
"""

import mujoco as mj
import numpy as np

ARM = 6


class WrenchEstimator:
    """Quasi-static external wrench at the pinch site, low-pass filtered.

    External joint torque is what the motors push against beyond the model:
    tau_ext = bias - gravcomp - tau_motor. The pinch-site Jacobian maps it to a
    Cartesian wrench by least squares. A one-pole filter with time constant
    `tau` stands in for current-sensor filtering; `noise` adds white force
    noise in newtons so controllers are tuned against a realistic floor.
    """

    def __init__(self, model, tau=0.02, noise=0.0, rng=None):
        self.model = model
        self.tau = tau
        self.noise = noise
        self.rng = rng or np.random.default_rng(0)
        self.value = np.zeros(6)
        self.site = model.site("pinch").id
        self._jp = np.zeros((3, model.nv))
        self._jr = np.zeros((3, model.nv))

    def raw(self, data):
        m = self.model
        dof = m.jnt_dofadr[:ARM]
        tau_motor = data.actuator_force[:ARM]
        tau_ext = data.qfrc_bias[dof] - data.qfrc_gravcomp[dof] - tau_motor
        mj.mj_jacSite(m, data, self._jp, self._jr, self.site)
        J = np.vstack([self._jp[:, dof], self._jr[:, dof]])
        # J^T w = tau_ext. Damped least squares keeps singular poses bounded.
        w = np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), J @ tau_ext)
        return w

    def update(self, data, dt):
        w = self.raw(data)
        if self.noise:
            w[:3] += self.rng.normal(0, self.noise, 3)
            w[3:] += self.rng.normal(0, self.noise * 0.05, 3)
        a = dt / (self.tau + dt)
        self.value = self.value + a * (w - self.value)
        return self.value


def true_pin_force(model, data):
    """World-frame force the environment (floor, socket) applies to the pin."""
    pin = model.geom("pin").id
    total = np.zeros(3)
    f6 = np.zeros(6)
    for i, c in enumerate(data.contact):
        if pin not in c.geom:
            continue
        other = c.geom[1] if c.geom[0] == pin else c.geom[0]
        body = model.body(model.geom_bodyid[other]).name
        if body not in ("world", "socket"):
            continue
        mj.mj_contactForce(model, data, i, f6)
        f = c.frame.reshape(3, 3).T @ f6[:3]
        # Contact force acts on geom[1] along +normal by convention.
        total += f if c.geom[1] == pin else -f
    return total
