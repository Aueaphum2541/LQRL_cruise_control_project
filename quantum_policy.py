
import numpy as np

def Rx(theta):
    c = np.cos(theta/2.0); s = np.sin(theta/2.0)
    return np.array([[c, -1j*s], [-1j*s, c]])

def Ry(theta):
    c = np.cos(theta/2.0); s = np.sin(theta/2.0)
    return np.array([[c, -s], [s, c]])

def Rz(theta):
    return np.array([[np.exp(-1j*theta/2.0), 0.0],[0.0, np.exp(1j*theta/2.0)]])

def expect_z(state):
    return float(np.real(np.abs(state[0])**2 - np.abs(state[1])**2))

class QuantumPolicy:
    def __init__(self, action_bounds=(-3.0, 3.0), seed=7):
        self.low, self.high = action_bounds
        self.rng = np.random.default_rng(seed)
        self.theta = np.array([0.8, 0.6, 0.2, 0.7, -0.3, 2.0, 0.0], dtype=float)

    def encode(self, x):
        z, v_r, v_e = x
        return np.tanh(np.array([0.15*z, 0.1*v_r, 0.05*v_e]))

    def vqc_forward(self, x):
        phi = self.encode(x)
        state = np.array([1.0+0j, 0.0+0j])
        U = Rx(phi[0]) @ Ry(phi[1]) @ Rz(phi[2])
        state = U @ state
        l1, l2 = self.theta[3], self.theta[4]
        state = Ry(l1) @ Rx(l2) @ state
        ez = expect_z(state)
        return ez

    def action(self, x):
        ez = self.vqc_forward(x)
        scale = self.theta[5]; bias = self.theta[6]
        u = np.tanh(scale*ez + bias)
        return self.low + 0.5*(u+1.0)*(self.high - self.low)

    def params(self):
        return self.theta

    def set_params(self, th):
        self.theta = th.astype(float)

    def grad_estimate(self, loss_fn, x, meta, eps=1e-3):
        g = np.zeros_like(self.theta)
        base = self.theta.copy()
        f0 = loss_fn(base, x, meta)
        for i in range(len(g)):
            th = base.copy(); th[i] += eps
            f1 = loss_fn(th, x, meta)
            g[i] = (f1 - f0)/eps
        return g
