"""Double-pendulum physics and state encoding.

Angles are measured from the downward vertical. State order:
theta1, theta2, omega1, omega2.
Encoded observations are [sin(theta1), cos(theta1), sin(theta2),
cos(theta2), omega1, omega2].
"""
import numpy as np

L1 = 1.0
L2 = 1.0
M1 = 1.0
M2 = 1.0
G = 9.81


def derivatives(state):
    t1, t2, w1, w2 = state
    delta = t1 - t2
    den = 2 * M1 + M2 - M2 * np.cos(2 * delta)

    a1 = (
        -G * (2 * M1 + M2) * np.sin(t1)
        - M2 * G * np.sin(t1 - 2 * t2)
        - 2 * np.sin(delta) * M2
        * (w2 * w2 * L2 + w1 * w1 * L1 * np.cos(delta))
    ) / (L1 * den)

    a2 = (
        2 * np.sin(delta) * (
            w1 * w1 * L1 * (M1 + M2)
            + G * (M1 + M2) * np.cos(t1)
            + w2 * w2 * L2 * M2 * np.cos(delta)
        )
    ) / (L2 * den)

    return np.array([w1, w2, a1, a2], dtype=np.float64)


def rk4_step(state, dt):
    k1 = derivatives(state)
    k2 = derivatives(state + 0.5 * dt * k1)
    k3 = derivatives(state + 0.5 * dt * k2)
    k4 = derivatives(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)


def encode_state(state):
    t1, t2, w1, w2 = state
    return np.array(
        [np.sin(t1), np.cos(t1), np.sin(t2), np.cos(t2), w1, w2],
        dtype=np.float32
    )


def decode_angles(encoded):
    t1 = np.arctan2(encoded[..., 0], encoded[..., 1])
    t2 = np.arctan2(encoded[..., 2], encoded[..., 3])
    return t1, t2


def random_initial_state(rng):
    return np.array([
        rng.uniform(-np.pi, np.pi),
        rng.uniform(-np.pi, np.pi),
        rng.uniform(-1.5, 1.5),
        rng.uniform(-1.5, 1.5)
    ], dtype=np.float64)
