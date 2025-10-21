# sim_pygame.py
import os
import csv
import json
import numpy as np

import pygame
import imageio
import pandas as pd
import matplotlib.pyplot as plt

from acc_env import ACCEnv
from quantum_policy import QuantumPolicy
from lyapunov import LyapunovModule


def world_to_screen(x, scale=8.0, offset=50):
    """Map world x (m) to screen x (px) for a simple lane rendering."""
    return int(offset + scale * x)


def run_sim_and_record():
    # ---- Load config ----
    cfg = json.load(open("config.json"))
    dt = float(cfg.get("dt", 0.05))
    fps = int(cfg.get("video_fps", 20))
    sim_duration = float(cfg.get("sim_duration_sec", 30.0))

    # ---- Init modules ----
    pygame.init()
    W, H = 1000, 340
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("LQRL Cruise Control Simulation")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("arial", 16)

    env = ACCEnv(
        dt=dt,
        h=cfg.get("headway_h", 1.2),
        d0=cfg.get("d0", 5.0),
        u_min=cfg.get("u_min", -3.0),
        u_max=cfg.get("u_max", 3.0),
        seed=cfg.get("seed", 7),
    )
    agent = QuantumPolicy(
        action_bounds=(cfg.get("u_min", -3.0), cfg.get("u_max", 3.0)),
        seed=cfg.get("seed", 7),
    )
    ly = LyapunovModule(
        beta=cfg.get("beta", 0.6),
        gamma=cfg.get("gamma", 0.05),
        c_decay=cfg.get("c_decay", 0.05),
        lam=cfg.get("lambda_stab", 2.0),
    )

    # Load trained params if exist
    if os.path.exists("checkpoints/agent.npy"):
        agent.set_params(np.load("checkpoints/agent.npy"))

    # ---- CSV logger ----
    csv_path = "simulation_log.csv"
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    csv_f = open(csv_path, "w", newline="")
    logger = csv.writer(csv_f)
    logger.writerow(["t", "z", "v_r", "v_e", "u", "a_l", "Vx", "Vdot"])

    # ---- Video recorder ----
    mp4_path = "simulation_run.mp4"
    frames = []

    # ---- State for drawing ----
    pos_e, pos_l = 0.0, 20.0  # world x for ego/lead (m)
    v_l = env.x[2] + env.x[1]  # approximate initial lead speed

    sim_time = 0.0
    running = True
    print("Simulation running... (ESC or window close to stop)")

    try:
        while running and sim_time < sim_duration:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                    running = False

            # ---- Compute action ----
            x = env.x.copy()  # [z, v_r, v_e]
            u = agent.action(x)
            a_l = env.lead_profile(env.t)
            v_l += a_l * dt

            # ---- Lyapunov stats ----
            pen, Vx, Vdot = ly.penalty(x, u, a_l, env.h)

            # ---- Step environment ----
            x_next, u_applied, _ = env.step(u)
            env.u_prev = u_applied
            z, v_r, v_e = x_next

            # ---- Update world positions (for drawing only) ----
            pos_e += x_next[2] * dt
            pos_l += v_l * dt

            # ---- Draw ----
            screen.fill((245, 248, 250))
            lane_y = H // 2
            pygame.draw.rect(screen, (220, 220, 220), (0, lane_y - 20, W, 40))

            xe = world_to_screen(pos_e % 120, scale=6.0, offset=60)
            xl = world_to_screen(pos_l % 120, scale=6.0, offset=60)

            # ego car
            pygame.draw.rect(screen, (40, 140, 200), (xe, lane_y - 28, 50, 18))
            # lead car
            pygame.draw.rect(screen, (80, 200, 120), (xl, lane_y + 10, 50, 18))

            # Text overlays
            lines = [
                f"z: {z: .2f} m   v_rel: {v_r: .2f} m/s   v_e: {v_e: .2f} m/s",
                f"u (ego accel): {u_applied: .2f} m/s^2   a_lead: {a_l: .2f} m/s^2",
                f"V(x): {Vx: .3f}    dV/dt: {Vdot: .3f}",
                f"time: {env.t: .2f}s",
            ]
            for i, s in enumerate(lines):
                surf = font.render(s, True, (30, 30, 30))
                screen.blit(surf, (18, 16 + 20 * i))

            pygame.display.flip()
            clock.tick(fps)

            # ---- Capture frame for video ----
            surf = pygame.display.get_surface()
            frame = pygame.surfarray.array3d(surf).swapaxes(0, 1)  # (H,W,3)
            frames.append(frame)

            # ---- Log CSV ----
            logger.writerow([env.t, z, v_r, v_e, u_applied, a_l, Vx, Vdot])

            # ---- Advance ----
            env.x = x_next
            sim_time += dt

    finally:
        csv_f.close()
        # Save MP4 (use mimsave for simplicity)
        imageio.mimsave(mp4_path, frames, fps=fps)
        pygame.quit()
        print(f"Saved CSV: {csv_path}")
        print(f"Saved MP4: {mp4_path}")


def plot_results(csv_path="simulation_log.csv", out_png="simulation_plots.png"):
    """Create summary plots from the CSV log and save as PNG."""
    if not os.path.exists(csv_path):
        print(f"[WARN] CSV not found: {csv_path}")
        return

    df = pd.read_csv(csv_path)

    fig = plt.figure(figsize=(10, 8))

    # 1) spacing error
    ax1 = fig.add_subplot(3, 1, 1)
    ax1.plot(df["t"], df["z"], label="Spacing error (z)")
    ax1.set_ylabel("z (m)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best")

    # 2) velocities (relative and ego)
    ax2 = fig.add_subplot(3, 1, 2)
    ax2.plot(df["t"], df["v_r"], label="Relative speed v_r")
    ax2.plot(df["t"], df["v_e"], label="Ego speed v_e", alpha=0.8)
    ax2.set_ylabel("Velocity (m/s)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="best")

    # 3) Lyapunov derivative
    ax3 = fig.add_subplot(3, 1, 3)
    ax3.plot(df["t"], df["Vdot"], label="Lyapunov derivative dV/dt")
    ax3.axhline(0.0, linestyle="--")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("dV/dt")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="best")

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print(f"Saved plot: {out_png}")
    plt.show()


if __name__ == "__main__":
    run_sim_and_record()
    plot_results()
