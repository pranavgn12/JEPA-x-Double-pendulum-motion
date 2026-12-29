"""Interactive live double-pendulum simulation (no ML)."""
import numpy as np
import pygame
from physics import rk4_step, encode_state, random_initial_state

pygame.init()
screen = pygame.display.set_mode((800, 650))
pygame.display.set_caption("Double Pendulum | Data Collection Physics")
clock = pygame.time.Clock()
font = pygame.font.SysFont("sans", 18)
rng = np.random.default_rng()
state = random_initial_state(rng)
trail = []
dt = 0.01
running = True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
            state = random_initial_state(rng)
            trail.clear()

    for _ in range(4):
        state = rk4_step(state, dt)

    row = encode_state(state)
    t1 = np.arctan2(row[0], row[1])
    t2 = np.arctan2(row[2], row[3])
    pivot = (400, 150)
    x1 = pivot[0] + 150*np.sin(t1)
    y1 = pivot[1] + 150*np.cos(t1)
    x2 = x1 + 150*np.sin(t2)
    y2 = y1 + 150*np.cos(t2)
    p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
    trail.append(p2)
    trail = trail[-1500:]

    screen.fill((17, 19, 25))
    if len(trail) > 1:
        pygame.draw.lines(screen, (165, 90, 180), False, trail, 2)
    pygame.draw.line(screen, (190, 195, 205), pivot, p1, 4)
    pygame.draw.line(screen, (190, 195, 205), p1, p2, 4)
    pygame.draw.circle(screen, (70, 160, 245), p1, 11)
    pygame.draw.circle(screen, (245, 185, 75), p2, 12)
    pygame.draw.circle(screen, (240, 240, 245), pivot, 5)
    screen.blit(font.render("R: randomize initial conditions", True,
                            (190, 195, 205)), (20, 610))
    pygame.display.flip()
    clock.tick(60)

pygame.quit()
