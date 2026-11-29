from dataclasses import dataclass
import jax.numpy as jnp
import numpy as np

@dataclass(frozen=True)
class PendubotModel:

    # Default parameters
    m1: float = 1.0     # Masses (kg)
    m2: float = 1.0
    l1: float = 1.0     # Lengths (m)
    l2: float = 1.0
    g: float = 9.81     # Gravitational acceleration (m/s²)

    # centroids
    @property
    def r1(self): return self.l1 / 2.0
    @property
    def r2(self): return self.l2 / 2.0
    @property
    def inertia1(self): return self.m1 * self.l1**2 / 12.0
    @property
    def inertia2(self): return self.m2 * self.l2**2 / 12.0

    def helper_terms(self):
        a = self.inertia1 + self.m1 * self.r1**2 + self.m2 * self.l1**2
        b = self.m2 * self.l1 * self.r2
        d = self.inertia2 + self.m2 * self.r2**2
        return a, b, d

    def equations_of_motion(self, q: jnp.ndarray | np.ndarray, dq: jnp.ndarray | np.ndarray):
        """Calculate M(q), c(q, dq), G(q)"""
        a, b, d = self.helper_terms()
        q1, q2 = q
        dq1, dq2 = dq

        M11 = a + d + 2 * b * jnp.cos(q2)
        M12 = d + b * jnp.cos(q2)
        M = jnp.array([[M11, M12], [M12, d]])

        c1 = -b * jnp.sin(q2) * (2 * dq1 * dq2 + dq2**2)
        c2 = b * jnp.sin(q2) * dq1**2
        c = jnp.array([c1, c2])

        G2 = self.m2 * self.g * self.r2 * jnp.sin(q1 + q2)
        G1 = (self.m1 * self.r1 + self.m2 * self.l1) * self.g * jnp.sin(q1) + G2
        G = jnp.array([G1, G2])
        return M, c, G


    def dynamics(self, x: jnp.ndarray | np.ndarray, u: float | jnp.ndarray | np.ndarray):
        """Return f(x, u) for x = [q1, q2, dq1, dq2] and joint 1 torque u."""
        x = jnp.asarray(x)
        u = jnp.asarray(u)
        assert x.shape == (4,), f"Expected x to be of shape (4,), got {x.shape}"
        if u.shape == (1,):
            u = u[0]
        elif u.shape != ():
            raise ValueError(f"Expected one shoulder torque, got shape {u.shape}")

        q, dq = x[:2], x[2:]

        M, c, G = self.equations_of_motion(q, dq)
        rho1 = u - c[0] - G[0]
        rho2 = -c[1] - G[1]

        M11, M12 = M[0]
        M22 = M[1, 1]

        a, b, d = self.helper_terms()
        delta = a * d - (b * jnp.cos(q[1]))**2
        return jnp.array([
            dq[0], 
            dq[1], 
            (M22 * rho1 - M12 * rho2) / delta,
            (-M12 * rho1 + M11 * rho2) / delta
        ])
        
