"""Small synthetic weak phase edge, generated locally without measured data."""

import numpy as np
from scipy.special import ndtr

from probe_core import rotation, wavelength


def example():
    # The two shells are known reciprocal lattice frequencies in the scan frame.
    n, d = 96, 48
    r = 8.2
    half_angle = 0.032 / wavelength(60)
    scan = np.indices((n, n)).reshape(2, -1).T
    yy, xx = scan.T
    sheet = ndtr((xx - 34 - 4 * np.tanh((yy - 45.0) / 8)) / 1.25)
    # First-order shifted pupils and Gaussian quadrature over defocus.
    angle = np.deg2rad([9.0, 69.0, 129.0, 39.0, 99.0, 159.0])
    q = (
        np.array([np.sin(angle), np.cos(angle)]).T
        * np.repeat([0.45, 0.45 * np.sqrt(3)], 3)[:, None]
    )
    amps = np.repeat([0.065, 0.045], 3)
    det = q @ rotation(18).T / half_angle
    y, x = (np.indices((d, d)) - 23.55) / r
    coef = 0.5j * sheet[:, None] * amps * np.exp(2j * np.pi * 0.3125 * (scan @ q.T))
    coeff = np.column_stack([np.ones(len(scan)), coef, -coef.conj()])
    focus, weight = np.polynomial.hermite.hermgauss(7)
    # Average over a small basis of translated pupils without storing a 5D wave.
    waves = []
    for z, w in zip(focus, weight):

        def pupil(y, x):
            t = x * x + y * y
            phase = (
                (0.65 + 0.85 * np.sqrt(2) * z) * t
                + 0.26 * (x * x - y * y)
                + 0.17 * x * t
            )
            return np.sqrt(ndtr((1 - np.sqrt(t)) * r / 0.35)) * np.exp(1j * phase)

        basis = [pupil(y, x)] + [
            pupil(y - s * dy, x - s * dx) for s in (1, -1) for dy, dx in det
        ]
        waves.append(
            np.asarray(basis).reshape(len(basis), -1) * np.sqrt(w / np.sqrt(np.pi))
        )
    frames = np.empty((len(scan), d * d), dtype=np.float32)
    for j in range(0, len(scan), 256):
        block = coeff[j : j + 256]
        frames[j : j + len(block)] = sum(abs(block @ b) ** 2 for b in waves)
    return frames.reshape(n, n, d, d)
