#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
from pathlib import Path
base_path = Path(__file__).resolve().parents[1]
sys.path.append(str(base_path))
import cupy as cp

def kinetic(vp: cp.ndarray, Q: float, QM: float = -1, wp: float = 1, dim: int = 1) -> float:
    """
    Compute the total kinetic energy of particles.

    Args:
        vp (np.ndarray): Particle velocities.
        Q (float): Particle charge.
        QM (float, optional): Charge-to-mass ratio (q/m). Default is -1.
        wp (float, optional): Particle weight. Default is 1.
        dim (int): Dimension 

    Returns:
        float: Total kinetic energy of the system.
    """
    return cp.sum((Q / QM) * (vp ** 2)) * 0.5
