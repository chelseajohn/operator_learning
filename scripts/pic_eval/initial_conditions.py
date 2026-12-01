#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
from pathlib import Path
base_path = Path(__file__).resolve().parents[1]
sys.path.append(str(base_path))
import cupy as cp

def findsource():
    """
    Placeholder function for a particle source term.

    Returns:
        None: No source term is implemented.
    """
    return None

def truncated_normal(N, mean, std, L):
    """Gaussian truncated to [0, L), as IPPL's inverse transform sampling."""
    X = cp.random.normal(mean, std, size=N)
    bad = (X < 0) | (X >= L)
    while bool(bad.any()):
        X[bad] = cp.random.normal(mean, std, size=int(bad.sum()))
        bad = (X < 0) | (X >= L)
    return X

def inv_trans_sampling_gpu(alpha, k, L, N, dim=1,
                           max_iter=12, tol=1e-12,
                           dtype=cp.float64,
                           out_dtype=cp.float64,
                           label='weakLandau',
                           ref='pif'):
    """
    GPU inverse-transform sampling for initial condition generation.

    Returns:
        XP: shape (dim, N)
        VP: shape (dim, N)
    """

    # uniform u in [0, L_d)
    U0 = cp.random.rand(dim, N, dtype=dtype)
    Larr = cp.asarray(L, dtype=dtype).reshape(dim, 1)
    U = U0 * Larr
    if((label == 'weakLandau') or (label == 'strongLandau')): 
        # velocities: Maxwellian
        VP = cp.random.randn(dim, N, dtype=dtype)


        # initial guess
        X = U / (1.0 + alpha)

        # reshape k to (dim,1) for broadcasting
        karr = cp.asarray(k, dtype=dtype).reshape(dim, 1)

        # Newton iteration (vectorized over ALL particles)
        for _ in range(max_iter):
            f  = X + alpha * (cp.sin(karr * X) / karr) - U
            fp = 1.0 + alpha * cp.cos(karr * X)

            dX = f / fp
            Xnew = X - dX

            # global convergence check
            if cp.max(cp.abs(dX)) < tol:
                X = Xnew
                break

            X = Xnew
    elif((label == 'tsi') or (label == 'bti')):
        # uniform u in [0, L_d)
        X = U.copy()
        # initial guess
        X[dim-1] = U[dim-1] / (1.0 + alpha)

        # reshape k to (dim,1) for broadcasting
        karr = cp.asarray(k, dtype=dtype).reshape(dim, 1)

        # Newton iteration (vectorized over ALL particles)
        for _ in range(max_iter):
            f  = X[dim-1] + alpha * (cp.sin(karr[dim-1] * X[dim-1]) / karr[dim-1]) - U[dim-1]
            fp = 1.0 + alpha * cp.cos(karr[dim-1] * X[dim-1])

            dX = f / fp
            Xnew = X[dim-1] - dX

            # global convergence check
            if cp.max(cp.abs(dX)) < tol:
                X[dim-1] = Xnew
                break

            X[dim-1] = Xnew

        VP = cp.zeros([dim, N])
        if(label == 'tsi'):
            sigma = 0.1
        elif(label=='bti'):
            sigma = 1 / cp.sqrt(2)
        
        if(dim > 1):
            VP[0] = sigma * cp.random.randn(1, N)
        if(dim > 2):
            VP[1] = sigma * cp.random.randn(1, N)
        if(label == 'tsi'):
            Nhalf = int(N/2)
            VP[dim-1,:Nhalf] = -cp.pi/2.0 + sigma * cp.random.randn(Nhalf)
            VP[dim-1,Nhalf:] =  cp.pi/2.0 + sigma * cp.random.randn(Nhalf)
        elif(label=='bti'):
            ninetypercent = int(0.9*N)
            rem = N - ninetypercent
            VP[dim-1,:ninetypercent] = sigma * cp.random.randn(ninetypercent)
            VP[dim-1,ninetypercent:] =  4.0 + sigma * cp.random.randn(rem)

    elif(label == 'cyclotron'):
        assert dim == 2, 'Cyclotron test case only for 2D' 
        sigmas = cp.array([Larr[0]/30,Larr[1]/10]) / cp.sqrt(2) # Control the shape of the beam
        X = cp.random.randn(dim, N) * sigmas
        if(ref == 'pic'):
            X = X + cp.array([0.5*Larr[0], 0.5*Larr[1]])
            X = cp.mod(X, Larr)
        VP = cp.random.randn(dim, N)
        XP = X

    elif(label == 'penning'):
        assert dim == 3, 'Penning trap test case only for 3D' 
        sigmas = cp.array([3,1,4]) # Control shape of the bunch
        X = cp.zeros([dim, N])
        X[0] = truncated_normal(N, Larr[0]/2, sigmas[0], Larr[0])
        X[1] = truncated_normal(N, Larr[1]/2, sigmas[1], Larr[1])
        X[2] = truncated_normal(N, Larr[2]/2, sigmas[2], Larr[2])
        VP = cp.random.randn(dim, N)
        XP = X

    if((label != 'cyclotron') and (label != 'penning')):
        # periodic wrap to [0,L)
        XP = cp.mod(X, Larr)

    return XP.astype(out_dtype), VP.astype(out_dtype)
