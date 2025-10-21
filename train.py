
import numpy as np, json, os
from acc_env import ACCEnv
from lyapunov import LyapunovModule
from quantum_policy import QuantumPolicy

def main():
    cfg = json.load(open("config.json"))
    env = ACCEnv(dt=cfg["dt"], h=cfg["headway_h"], d0=cfg["d0"],
                 u_min=cfg["u_min"], u_max=cfg["u_max"], seed=cfg["seed"])
    ly  = LyapunovModule(beta=cfg["beta"], gamma=cfg["gamma"],
                         c_decay=cfg["c_decay"], lam=cfg["lambda_stab"])
    agent = QuantumPolicy(action_bounds=(cfg["u_min"], cfg["u_max"]), seed=cfg["seed"])

    alpha = cfg["alpha"]
    episodes = cfg["episodes"]
    horizon  = cfg["horizon"]

    os.makedirs("checkpoints", exist_ok=True)

    def step_loss(th, x, meta):
        agent.set_params(th)
        u = agent.action(x)
        r = env.reward(x, u, meta["u_prev"], wz=cfg["wz"], wa=cfg["wa"], wj=cfg["wj"])
        pen, Vx, dV = ly.penalty(x, u, meta["a_l"], env.h)
        return -r + pen

    for ep in range(episodes):
        x = env.reset()
        total_r, total_pen = 0.0, 0.0
        for t in range(horizon):
            u = agent.action(x)
            info = {"a_l": env.lead_profile(env.t), "u_prev": env.u_prev}
            pen, Vx, dV = ly.penalty(x, u, info["a_l"], env.h)

            g = agent.grad_estimate(step_loss, x, info, eps=1e-3)
            new_th = agent.params() - alpha * g
            agent.set_params(new_th)

            x_next, u_applied, meta = env.step(agent.action(x))
            r = env.reward(x_next, u_applied, env.u_prev, wz=cfg["wz"], wa=cfg["wa"], wj=cfg["wj"])
            env.u_prev = u_applied

            total_r += r
            total_pen += pen
            x = x_next

        print(f"Episode {ep+1}/{episodes}: return={total_r:.2f}, LyapunovPenalty={total_pen:.2f}")
        if (ep+1) % 10 == 0:
            np.save("checkpoints/agent.npy", agent.params())

    np.save("checkpoints/agent.npy", agent.params())
    print("Saved weights to checkpoints/agent.npy")

if __name__ == "__main__":
    main()
