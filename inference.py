"""Side-by-side comparison: true simulated future vs JEPA-predicted future."""
import argparse
from pathlib import Path
import numpy as np
import pygame
import torch
from torch import nn
from physics import rk4_step, encode_state, decode_angles

CONTEXT, FUTURE, FEATURES, LATENT = 20, 20, 6, 32


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(CONTEXT*FEATURES, 128), nn.GELU(),
            nn.Linear(128, 64), nn.GELU(), nn.Linear(64, LATENT)
        )
    def forward(self, x):
        return self.net(x)


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(LATENT, 64), nn.GELU(),
                                 nn.Linear(64, LATENT))
    def forward(self, z):
        return self.net(z)


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(LATENT, 128), nn.GELU(),
            nn.Linear(128, 128), nn.GELU(),
            nn.Linear(128, FUTURE*FEATURES)
        )
    def forward(self, z):
        return self.net(z).view(-1, FUTURE, FEATURES)


def pendulum_positions(encoded, origin, scale=125):
    t1, t2 = decode_angles(encoded)
    x0, y0 = origin
    x1 = x0 + scale * np.sin(t1)
    y1 = y0 + scale * np.cos(t1)
    x2 = x1 + scale * np.sin(t2)
    y2 = y1 + scale * np.cos(t2)
    return (int(x1), int(y1)), (int(x2), int(y2))


def draw_pendulum(screen, states, index, origin, title, color, trail_color):
    pygame.draw.rect(screen, (23, 25, 32),
                     (origin[0]-175, 55, 350, 455), border_radius=12)
    font = pygame.font.SysFont("sans", 21, bold=True)
    screen.blit(font.render(title, True, (235, 238, 245)),
                (origin[0]-160, 70))
    pygame.draw.circle(screen, (225, 225, 230), origin, 5)
    points = []
    for row in states[:index+1]:
        p1, p2 = pendulum_positions(row, origin)
        points.append(p2)
    if len(points) > 1:
        pygame.draw.lines(screen, trail_color, False, points, 2)

    p1, p2 = pendulum_positions(states[index], origin)
    pygame.draw.line(screen, (190, 195, 205), origin, p1, 4)
    pygame.draw.line(screen, (190, 195, 205), p1, p2, 4)
    pygame.draw.circle(screen, color, p1, 10)
    pygame.draw.circle(screen, (245, 190, 75), p2, 11)


def predict_next_chunk(encoder, predictor, readout, context, mean, std, device):
    """Predict one FUTURE-sized chunk and return it in physical feature space."""
    normalized = (context[None, ...] - mean) / std
    x = torch.as_tensor(normalized, dtype=torch.float32, device=device)
    with torch.no_grad():
        z = predictor(encoder(x))
        chunk_norm = readout(z).cpu().numpy()[0]
    return chunk_norm * std.reshape(1, FEATURES) + mean.reshape(1, FEATURES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--speed", type=int, default=4,
                    help="Displayed simulation steps advanced per render frame.")
    args = ap.parse_args()
    if args.speed < 1:
        ap.error("--speed must be at least 1")

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        ap.error(f"Checkpoint not found: {checkpoint_path}. Run 'python train.py' first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    encoder, predictor, readout = Encoder().to(device), Predictor().to(device), Readout().to(device)
    encoder.load_state_dict(ckpt["context_encoder"])
    predictor.load_state_dict(ckpt["predictor"])
    readout.load_state_dict(ckpt["readout"])
    encoder.eval(); predictor.eval(); readout.eval()

    rng = np.random.default_rng(args.seed)
    from physics import random_initial_state
    real_state = random_initial_state(rng)
    initial_context = []
    for _ in range(CONTEXT):
        initial_context.append(encode_state(real_state))
        real_state = rk4_step(real_state, args.dt)

    mean = np.asarray(ckpt["mean"], dtype=np.float32).reshape(1, FEATURES)
    std = np.maximum(np.asarray(ckpt["std"], dtype=np.float32).reshape(1, FEATURES), 1e-5)

    # Keep a rolling 20-observation model context. New predictions are generated
    # only when playback approaches the end of the currently buffered rollout.
    model_context = np.asarray(initial_context, dtype=np.float32)
    real_states = list(initial_context)
    predicted_states = list(initial_context)

    def extend_rollout():
        nonlocal model_context, real_state
        chunk = predict_next_chunk(encoder, predictor, readout,
                                   model_context, mean, std, device)
        for row in chunk:
            predicted_states.append(row.astype(np.float32, copy=True))
        model_context = np.concatenate([model_context, chunk], axis=0)[-CONTEXT:]

        # Advance the physical reference by the same number of simulation steps.
        for _ in range(FUTURE):
            real_states.append(encode_state(real_state).astype(np.float32, copy=True))
            real_state = rk4_step(real_state, args.dt)

    extend_rollout()
    print(f"Device: {device}")
    print("Infinite autoregressive rollout running. Close the window to stop.")

    pygame.init()
    screen = pygame.display.set_mode((900, 590))
    pygame.display.set_caption("JEPA | Infinite Autoregressive Double Pendulum")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("sans", 17)
    index, paused, running = 0, False, True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_RIGHT:
                    index += 1
                elif event.key == pygame.K_LEFT:
                    index = max(0, index - 1)
                elif event.key == pygame.K_r:
                    index = 0

        if not paused:
            index += args.speed

        # Generate more predictions on demand, forever, in 20-step chunks.
        while index >= len(predicted_states) - 1:
            extend_rollout()

        screen.fill((14, 16, 22))
        # Limit the visible trail history so rendering cost does not grow forever.
        trail_start = max(0, index - 500)
        visible_real = real_states[trail_start:index + 1]
        visible_pred = predicted_states[trail_start:index + 1]
        draw_pendulum(screen, visible_real, len(visible_real) - 1, (225, 155),
                      "REAL SIMULATION", (75, 170, 245), (65, 105, 145))
        draw_pendulum(screen, visible_pred, len(visible_pred) - 1, (675, 155),
                      "JEPA AUTOREGRESSIVE", (100, 220, 155), (65, 135, 105))

        rollout_step = max(0, index - CONTEXT + 1)
        status = f"Rollout step: {rollout_step:,} | Time: {rollout_step * args.dt:.2f}s"
        screen.blit(font.render(status, True, (210, 215, 225)), (30, 535))
        screen.blit(font.render("SPACE pause | LEFT/RIGHT step | R restart view",
                                True, (155, 165, 180)), (30, 558))
        pygame.display.flip()
        clock.tick(30)

    pygame.quit()


if __name__ == "__main__":
    main()
