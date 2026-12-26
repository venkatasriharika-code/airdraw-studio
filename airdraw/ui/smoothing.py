"""One Euro filter — kills webcam jitter without making the pen feel laggy."""
import math
import time


class OneEuroFilter:
    def __init__(self, min_cutoff=1.2, beta=0.35, dcutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.dcutoff = float(dcutoff)
        self._x = None
        self._dx = 0.0
        self._t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self._x = None
        self._dx = 0.0
        self._t = None

    def __call__(self, x, t=None):
        t = time.perf_counter() if t is None else t
        x = float(x)
        if self._x is None:
            self._x, self._t = x, t
            return x
        dt = max(1e-3, t - self._t)
        dx = (x - self._x) / dt
        a_d = self._alpha(self.dcutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x
        self._x, self._dx, self._t = x_hat, dx_hat, t
        return x_hat


class OneEuroFilter2D:
    def __init__(self, min_cutoff=1.2, beta=0.35):
        self.fx = OneEuroFilter(min_cutoff, beta)
        self.fy = OneEuroFilter(min_cutoff, beta)

    def reset(self):
        self.fx.reset()
        self.fy.reset()

    def __call__(self, point, t=None):
        t = time.perf_counter() if t is None else t
        return self.fx(point[0], t), self.fy(point[1], t)
