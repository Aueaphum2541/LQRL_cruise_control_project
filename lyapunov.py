
class LyapunovModule:
    def __init__(self, beta=0.6, gamma=0.05, c_decay=0.05, lam=2.0):
        self.beta = beta
        self.gamma= gamma
        self.c    = c_decay
        self.lam  = lam

    def V(self, x):
        z, v_r, v_e = x
        return 0.5*(z*z + self.beta*v_r*v_r + self.gamma*v_e*v_e)

    def dVdt(self, x, u, a_l, h):
        z, v_r, v_e = x
        return z*(v_r - h*u) + self.beta*v_r*(a_l - u) + self.gamma*v_e*u

    def penalty(self, x, u, a_l, h):
        v  = self.V(x)
        dv = self.dVdt(x, u, a_l, h)
        g  = dv + self.c * v
        return self.lam * max(0.0, g), v, dv
