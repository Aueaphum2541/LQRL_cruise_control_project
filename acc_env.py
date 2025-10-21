
import numpy as np

class ACCEnv:
    """
    Continuous-time longitudinal dynamics (ego vs. lead).
    State x = [z, v_r, v_e]; z = d - (d0 + h * v_e), v_r = v_l - v_e, v_e = ego speed.
    Control u = a_e (ego acceleration). Lead acceleration a_l is exogenous.
    """
    def __init__(self, dt=0.05, h=1.2, d0=5.0, u_min=-3.0, u_max=3.0, seed=7):
        self.dt = dt
        self.h  = h
        self.d0 = d0
        self.u_min = u_min
        self.u_max = u_max
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        v_e0 = self.rng.uniform(15.0, 20.0)  # m/s
        v_l0 = v_e0 + self.rng.uniform(-2.0, 2.0)
        d0   = self.d0 + self.h * v_e0 + self.rng.uniform(-1.0, 1.0)
        z0   = d0 - (self.d0 + self.h * v_e0)
        v_r0 = v_l0 - v_e0
        self.x = np.array([z0, v_r0, v_e0], dtype=float)
        self.u_prev = 0.0
        self.t = 0.0
        return self.x.copy()

    def lead_profile(self, t):
        a_l = 0.8*np.sin(0.2*t) - 0.5*np.sin(0.05*t)   # m/s^2
        return a_l

    def step(self, u):
        u = float(np.clip(u, self.u_min, self.u_max))
        z, v_r, v_e = self.x
        a_l = self.lead_profile(self.t)
        z_dot  = v_r - self.h * u
        v_r_dot= a_l - u
        v_e_dot= u
        self.x += self.dt * np.array([z_dot, v_r_dot, v_e_dot])
        self.t += self.dt
        info = {"a_l": a_l, "u_prev": self.u_prev}
        return self.x.copy(), u, info

    def reward(self, x, u, u_prev, wz=1.0, wa=0.05, wj=0.02):
        z, v_r, v_e = x
        r = -(wz*z*z + wa*u*u + wj*(u - u_prev)**2)
        return r
