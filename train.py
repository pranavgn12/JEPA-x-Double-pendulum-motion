"""Train a small state-based JEPA with a lightweight latent-to-state readout.

The JEPA objective predicts the target encoder's future-window representation.
The readout is an auxiliary decoder so inference can display physical states.
"""
import argparse
import copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from generate_data import generate as generate_dataset

CONTEXT = 20
FUTURE = 20
FEATURES = 6
LATENT = 32


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(CONTEXT * FEATURES, 128), nn.GELU(),
            nn.Linear(128, 64), nn.GELU(),
            nn.Linear(64, LATENT)
        )

    def forward(self, x):
        return self.net(x)


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(LATENT, 64), nn.GELU(),
            nn.Linear(64, LATENT)
        )

    def forward(self, z):
        return self.net(z)


class Readout(nn.Module):
    """Maps predicted target latent to the next FUTURE encoded states."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(LATENT, 128), nn.GELU(),
            nn.Linear(128, 128), nn.GELU(),
            nn.Linear(128, FUTURE * FEATURES)
        )

    def forward(self, z):
        return self.net(z).view(-1, FUTURE, FEATURES)


def sample_windows(data, batch_size, mean, std, device):
    ntraj, nsteps, _ = data.shape
    starts_max = nsteps - CONTEXT - FUTURE
    ids = np.random.randint(0, ntraj, batch_size)
    starts = np.random.randint(0, starts_max + 1, batch_size)
    c = np.stack([data[i, s:s+CONTEXT] for i, s in zip(ids, starts)])
    f = np.stack([data[i, s+CONTEXT:s+CONTEXT+FUTURE] for i, s in zip(ids, starts)])
    c = (c - mean) / std
    f = (f - mean) / std
    return (torch.as_tensor(c, dtype=torch.float32, device=device),
            torch.as_tensor(f, dtype=torch.float32, device=device))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/trajectories.npz")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--steps-per-epoch", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--output", default="checkpoints/best_model.pt")
    args = ap.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Dataset not found: {data_path}")
        print("Generating the default training dataset (300 trajectories x 1200 steps)...")
        generate_dataset(data_path, trajectories=1000, steps=1200, dt=0.01, seed=42)

    raw = np.load(data_path)["states"].astype(np.float32)
    if raw.ndim != 3 or raw.shape[-1] != FEATURES or raw.shape[1] < CONTEXT + FUTURE:
        raise ValueError("Expected states shaped (trajectories, timesteps, 6).")
    if len(raw) < 2:
        raise ValueError("Need at least two trajectories for a trajectory-level split.")

    rng = np.random.default_rng(42)
    order = rng.permutation(len(raw))
    cut = max(1, min(len(raw)-1, int(0.9 * len(raw))))
    train, val = raw[order[:cut]], raw[order[cut:]]
    mean = train.mean(axis=(0, 1), keepdims=True)
    std = np.maximum(train.std(axis=(0, 1), keepdims=True), 1e-5)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, "| train trajectories:", len(train), "| val:", len(val))

    context_encoder = Encoder().to(device)
    target_encoder = copy.deepcopy(context_encoder).to(device)
    predictor = Predictor().to(device)
    readout = Readout().to(device)
    target_encoder.eval()
    for p in target_encoder.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        list(context_encoder.parameters()) +
        list(predictor.parameters()) +
        list(readout.parameters()),
        lr=args.lr, weight_decay=1e-5
    )

    best = float("inf")
    for epoch in range(args.epochs):
        context_encoder.train()
        predictor.train()
        readout.train()
        total = 0.0

        for _ in range(args.steps_per_epoch):
            context, future = sample_windows(
                train, args.batch_size, mean, std, device
            )
            z_context = context_encoder(context)
            predicted_z = predictor(z_context)

            with torch.no_grad():
                target_z = target_encoder(future)

            # JEPA latent prediction + auxiliary state readout.
            latent_loss = F.mse_loss(predicted_z, target_z)
            predicted_future = readout(predicted_z)
            state_loss = F.smooth_l1_loss(predicted_future, future)

            # Small anti-collapse regularizer on batch-wise latent variance.
            std_z = torch.sqrt(z_context.var(dim=0, unbiased=False) + 1e-4)
            variance_loss = F.relu(0.5 - std_z).mean()
            loss = latent_loss + 0.5 * state_loss + 0.02 * variance_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(context_encoder.parameters()) +
                list(predictor.parameters()) +
                list(readout.parameters()), 1.0
            )
            optimizer.step()

            with torch.no_grad():
                tau = 0.99
                for p, q in zip(context_encoder.parameters(), target_encoder.parameters()):
                    q.mul_(tau).add_(p, alpha=1.0-tau)

            total += latent_loss.item()

        # Validation on independent trajectories.
        context_encoder.eval()
        predictor.eval()
        target_encoder.eval()
        readout.eval()
        with torch.no_grad():
            vc, vf = sample_windows(val, args.batch_size, mean, std, device)
            vz = predictor(context_encoder(vc))
            vt = target_encoder(vf)
            val_loss = F.mse_loss(vz, vt).item()
            val_state = F.smooth_l1_loss(readout(vz), vf).item()

        print(f"Epoch {epoch+1:03d}/{args.epochs} | "
              f"train latent {total/args.steps_per_epoch:.5f} | "
              f"val latent {val_loss:.5f} | val state {val_state:.5f}")

        score = val_loss + 0.5 * val_state
        if score < best:
            best = score
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "context_encoder": context_encoder.state_dict(),
                "target_encoder": target_encoder.state_dict(),
                "predictor": predictor.state_dict(),
                "readout": readout.state_dict(),
                "mean": mean.astype(np.float32),
                "std": std.astype(np.float32),
                "context_length": CONTEXT,
                "future_length": FUTURE,
                "features": FEATURES,
                "latent_dim": LATENT,
                "dt": 0.01
            }, args.output)
            print("  Saved best checkpoint:", args.output)


if __name__ == "__main__":
    main()
