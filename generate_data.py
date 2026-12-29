"""Generate independent randomized double-pendulum trajectories."""
import argparse
from pathlib import Path
import numpy as np
from physics import rk4_step, encode_state, random_initial_state


def generate(output, trajectories=300, steps=1200, dt=0.01, seed=42):
    rng = np.random.default_rng(seed)
    data = np.empty((trajectories, steps, 6), dtype=np.float32)

    for i in range(trajectories):
        state = random_initial_state(rng)
        for j in range(steps):
            data[i, j] = encode_state(state)
            state = rk4_step(state, dt)

        if (i + 1) % 25 == 0 or i + 1 == trajectories:
            print(f"Generated {i + 1}/{trajectories} trajectories")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, states=data, dt=np.float32(dt))
    print(f"Saved {data.shape} to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/trajectories.npz")
    parser.add_argument("--trajectories", type=int, default=300)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(args.output, args.trajectories, args.steps, args.dt, args.seed)
