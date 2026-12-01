#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
from pathlib import Path
base_path = Path(__file__).resolve().parents[1]
sys.path.append(str(base_path))
import cupy as cp
from cupyx import scatter_add
import cufinufft

# Relative tolerance of the NUFFTs of the PIF reference solver (1e-12 for the
# accuracy runs; looser values, e.g. 1e-6, for timings). Set with set_nufft_eps
# or the eval option pifNufftTol.
NUFFT_EPS = 1e-12


def set_nufft_eps(eps):
    global NUFFT_EPS
    NUFFT_EPS = float(eps)


def scatterFourier(XP, SHat, NG, N, Q, L, dim, testCase, wp=1):
    """
    Spectrally interpolate particle charges to Fourier-space grid using NUFFT.

    Args:
        XP (cp.ndarray): Particle positions (ND array, shape [dim, N]).
        Shat (cp.ndarray): Shape factors in Fourier space.
        NG: Number of grid points in each dimension (currently same in all dimensions).
        N (int): Number of particles.
        Q (float): Particle charge.
        L (cp.ndarray): Domain lengths in each dimension as an array.
        testCase (str): Testcase label
        wp (float, optional): Particle weights. Default is 1.

    Returns:
        cp.ndarray: Fourier-space charge density rhoHat.

    Notes:
        - Uses NUFFT (non-uniform FFT) to map irregular particle positions to uniform Fourier grid.
        - Useful in spectral Poisson solvers or FNO-based PIC implementations.
    """
    if dim == 1:
        rhoHat = Q * SHat * (cufinufft.nufft1d1(
                XP[0] * 2 * cp.pi / L[0],
                0j + cp.zeros(N) + wp,
                n_modes=NG,
                eps=NUFFT_EPS,
                isign=-1,
                modeord=1)) / L[0]

    elif(dim == 2):
        if(testCase == 'cyclotron'):
            # Note this is not exactly rhoHat as it is not multiplied 
            # by Q and SHat but this is what is needed in the free space
            # PIF algorithm
            rhoHat = cufinufft.nufft2d1(
                    XP[0] * cp.pi / L[0],
                    XP[1] * cp.pi / L[1],
                    0j + cp.zeros(N) + wp,
                    n_modes=(2*NG,2*NG),
                    eps=NUFFT_EPS,
                    isign=-1,
                    modeord=1) / ((2 * L[0]) * (2 * L[1]))
        else:
            rhoHat = Q * SHat * (cufinufft.nufft2d1(
                    XP[0] * 2 * cp.pi / L[0],
                    XP[1] * 2 * cp.pi / L[1],
                    0j + cp.zeros(N) + wp,
                    n_modes=(NG,NG),
                    eps=NUFFT_EPS,
                    isign=-1,
                    modeord=1)) / (L[0] * L[1])
    else:
        rhoHat = Q * SHat * (cufinufft.nufft3d1(
                XP[0] * 2 * cp.pi / L[0],
                XP[1] * 2 * cp.pi / L[1],
                XP[2] * 2 * cp.pi / L[2],
                0j + cp.zeros(N) + wp,
                n_modes=(NG,NG,NG),
                eps=NUFFT_EPS,
                isign=-1,
                modeord=1,
                gpu_method=3)) / (L[0] * L[1] * L[2])

    return rhoHat


def gatherFourier(XP, EHat, SHat, QM, L, dim, testCase, wp=1):
    if dim == 1:
        coeff1 = EHat * SHat
        Ep = cp.real(cufinufft.nufft1d2(XP[0] * 2 * cp.pi / L[0], coeff1, eps=NUFFT_EPS, isign=1, modeord=1))
        a = (QM / wp) * Ep
    elif(dim == 2):
        if(testCase == 'cyclotron'):
            assert dim == 2, 'Cyclotron test case only for 2D' 
            Exp = cp.real(cufinufft.nufft2d2(XP[0] * cp.pi / L[0] + cp.pi, XP[1] * cp.pi / L[1] + cp.pi, EHat[0], eps=NUFFT_EPS, isign=1, modeord=1))
            Eyp = cp.real(cufinufft.nufft2d2(XP[0] * cp.pi / L[0] + cp.pi, XP[1] * cp.pi / L[1] + cp.pi, EHat[1], eps=NUFFT_EPS, isign=1, modeord=1))
            a1 = (QM / wp) * Exp
            a2 = (QM / wp) * Eyp
            Ep = cp.stack([Exp, Eyp], axis=0)
            a = cp.stack([a1, a2], axis=0)

        else:
            coeff1 = EHat[0] * SHat
            Exp = cp.real(cufinufft.nufft2d2(XP[0] * 2 * cp.pi / L[0], XP[1] * 2 * cp.pi / L[1], coeff1, eps=NUFFT_EPS, isign=1, modeord=1))
            coeff2 = EHat[1] * SHat
            Eyp = cp.real(cufinufft.nufft2d2(XP[0] * 2 * cp.pi / L[0], XP[1] * 2 * cp.pi / L[1], coeff2, eps=NUFFT_EPS, isign=1, modeord=1))
            a1 = (QM / wp) * Exp
            a2 = (QM / wp) * Eyp
            Ep = cp.stack([Exp, Eyp], axis=0)
            a = cp.stack([a1, a2], axis=0)
    else:
        coeff1 = EHat[0] * SHat
        Exp = cp.real(cufinufft.nufft3d2(XP[0] * 2 * cp.pi / L[0], XP[1] * 2 * cp.pi / L[1], XP[2] * 2 * cp.pi / L[2], coeff1, eps=NUFFT_EPS, isign=1, modeord=1))
        coeff2 = EHat[1] * SHat
        Eyp = cp.real(cufinufft.nufft3d2(XP[0] * 2 * cp.pi / L[0], XP[1] * 2 * cp.pi / L[1], XP[2] * 2 * cp.pi / L[2], coeff2, eps=NUFFT_EPS, isign=1, modeord=1))
        coeff3 = EHat[2] * SHat
        Ezp = cp.real(cufinufft.nufft3d2(XP[0] * 2 * cp.pi / L[0], XP[1] * 2 * cp.pi / L[1], XP[2] * 2 * cp.pi / L[2], coeff3, eps=NUFFT_EPS, isign=1, modeord=1))
        a1 = (QM / wp) * Exp
        a2 = (QM / wp) * Eyp
        a3 = (QM / wp) * Ezp
        Ep = cp.stack([Exp, Eyp, Ezp], axis=0)
        a = cp.stack([a1, a2, a3], axis=0)
        

    return Ep, a


def p2g_g2p_nostencil_arrays(XP, DX, NG, L, dim,
                             testCase,
                             Q=None, rho_back=0.0,
                             E=None, QM=None,
                             return_Ep=True):
    """
    Unified matrix-free PIC scatter/gather without 3N/9N/27N arrays.

    Fully vectorized on GPU, works for 1D, 2D and 3D.
    """

    rho = None
    Ep = None
    a = None

    if dim == 1:
        x = XP
        NGx = int(NG)
        dx = float(DX[0])

        # primary grid index
        g1 = cp.floor(x / dx).astype(cp.int32)
        #For periodic wrapping
        g = cp.stack([g1 - 1, g1, g1 + 1], axis=0) % NGx

        delta = x % dx
        w0 = (1.0 - delta) ** 2 / 2.0
        w2 = delta ** 2 / 2.0
        w1 = 1.0 - (w0 + w2)

        if Q is not None:
            rho = cp.zeros(NGx)
            scatter_add(rho, g[0], w0)
            scatter_add(rho, g[1], w1)
            scatter_add(rho, g[2], w2)
            rho = (Q / dx) * rho + rho_back

        if E is not None:
            Egrid = E.reshape(-1)
            # gather & accumulate per stencil
            Ep_vals = w0*Egrid[g[0]] + w1*Egrid[g[1]] + w2*Egrid[g[2]]
            Ep_ = Ep_vals
            Ep = Ep_.astype(cp.float32) if return_Ep else None
            if QM is not None:
                a = QM * Ep_
            else:
                a = None

        return rho, Ep, a

    elif dim == 2:
        x = XP[0,:]
        y = XP[1,:]
        NGx, NGy = int(NG), int(NG)
        dx, dy = float(DX[0]), float(DX[1])

        gx0 = cp.floor(x / dx).astype(cp.int32)
        gy0 = cp.floor(y / dy).astype(cp.int32)

        if(testCase == 'cyclotron'):
            gx = cp.stack([gx0-1, gx0, gx0+1], axis=0)
            gy = cp.stack([gy0-1, gy0, gy0+1], axis=0)
        else:
            #For periodic wrapping
            gx = cp.stack([gx0-1, gx0, gx0+1], axis=0) % NGx
            gy = cp.stack([gy0-1, gy0, gy0+1], axis=0) % NGy
        
        a_ = x % dx
        b_ = y % dy
        tot = (dx*dy)**2

        c1 = (dx - a_)**2
        c2 = (dy - b_)**2
        c3 = dx**2 + 2*dx*a_ - 2*a_**2
        c4 = dy**2 + 2*dy*b_ - 2*b_**2

        # stencil weights
        A = c1*c2/(4*tot)
        B = c2*c3/(4*tot)
        C = a_**2*c2/(4*tot)
        D = c1*c4/(4*tot)
        F = a_**2*c4/(4*tot)
        G = b_**2*c1/(4*tot)
        H = b_**2*c3/(4*tot)
        I = a_**2*b_**2/(4*tot)
        E0 = 1 - A - B - C - D - F - G - H - I

        if Q is not None:
            rho_flat = cp.zeros(NGx*NGy)

            def flat(ix, iy): return NGy*ix + iy

            # scatter each stencil individually
            scatter_add(rho_flat, flat(gx[0], gy[0]), A)
            scatter_add(rho_flat, flat(gx[1], gy[0]), B)
            scatter_add(rho_flat, flat(gx[2], gy[0]), C)
            scatter_add(rho_flat, flat(gx[0], gy[1]), D)
            scatter_add(rho_flat, flat(gx[1], gy[1]), E0)
            scatter_add(rho_flat, flat(gx[2], gy[1]), F)
            scatter_add(rho_flat, flat(gx[0], gy[2]), G)
            scatter_add(rho_flat, flat(gx[1], gy[2]), H)
            scatter_add(rho_flat, flat(gx[2], gy[2]), I)

            rho = (Q / (dx*dy)) * rho_flat.reshape(NGx, NGy)

            if(testCase != 'cyclotron'):
                rho  = rho + rho_back

        if E is not None:
            Ex = E[0].reshape(-1)
            Ey = E[1].reshape(-1)
            def flat(ix, iy): return NGy*ix + iy

            # accumulate stencil contributions directly
            Exp = (A*Ex[flat(gx[0],gy[0])] + B*Ex[flat(gx[1],gy[0])] + C*Ex[flat(gx[2],gy[0])] +
                   D*Ex[flat(gx[0],gy[1])] + E0*Ex[flat(gx[1],gy[1])] + F*Ex[flat(gx[2],gy[1])] +
                   G*Ex[flat(gx[0],gy[2])] + H*Ex[flat(gx[1],gy[2])] + I*Ex[flat(gx[2],gy[2])])

            Eyp = (A*Ey[flat(gx[0],gy[0])] + B*Ey[flat(gx[1],gy[0])] + C*Ey[flat(gx[2],gy[0])] +
                   D*Ey[flat(gx[0],gy[1])] + E0*Ey[flat(gx[1],gy[1])] + F*Ey[flat(gx[2],gy[1])] +
                   G*Ey[flat(gx[0],gy[2])] + H*Ey[flat(gx[1],gy[2])] + I*Ey[flat(gx[2],gy[2])])

            if return_Ep:
                Ep = cp.stack([Exp, Eyp], axis=0)

            if QM is not None:
                a = QM * cp.stack([Exp,Eyp], axis=0)

        return rho, Ep, a

    else:
        x = XP[0, :]
        y = XP[1, :]
        z = XP[2, :]
        
        NGx, NGy, NGz = int(NG), int(NG), int(NG)
        dx, dy, dz = float(DX[0]), float(DX[1]), float(DX[2])
        
        # base cell indices
        gx0 = cp.floor(x / dx).astype(cp.int32)
        gy0 = cp.floor(y / dy).astype(cp.int32)
        gz0 = cp.floor(z / dz).astype(cp.int32)
        
        # periodic stencil indices
        gx = cp.stack([gx0-1, gx0, gx0+1], axis=0) % NGx
        gy = cp.stack([gy0-1, gy0, gy0+1], axis=0) % NGy
        gz = cp.stack([gz0-1, gz0, gz0+1], axis=0) % NGz
        
        # local coordinates
        a_ = x % dx
        b_ = y % dy
        c_ = z % dz
        
        # normalization
        tot = (dx * dy * dz)**2
        
        # 1D shape components (same pattern as 2D)
        cx1 = (dx - a_)**2
        cx2 = dx**2 + 2*dx*a_ - 2*a_**2
        cx3 = a_**2
        
        cy1 = (dy - b_)**2
        cy2 = dy**2 + 2*dy*b_ - 2*b_**2
        cy3 = b_**2
        
        cz1 = (dz - c_)**2
        cz2 = dz**2 + 2*dz*c_ - 2*c_**2
        cz3 = c_**2
        
        # helper
        def flat(ix, iy, iz):
            return (NGy * NGz) * ix + NGz * iy + iz
        
        if Q is not None:
            rho_flat = cp.zeros(NGx * NGy * NGz)

            wx = [cx1, cx2, cx3]
            wy = [cy1, cy2, cy3]
            wz = [cz1, cz2, cz3]

            # 27 stencil contributions
            for i in range(3):
                for j in range(3):
                    for k in range(3):
                        w = (wx[i] * wy[j] * wz[k]) / (8 * tot)
                        scatter_add(rho_flat,
                                    flat(gx[i], gy[j], gz[k]),
                                    w)

            rho = (Q / (dx * dy * dz)) * rho_flat.reshape(NGx, NGy, NGz)
            rho = rho + rho_back

        if E is not None:
            Ex = E[0].reshape(-1)
            Ey = E[1].reshape(-1)
            Ez = E[2].reshape(-1)

            Exp = 0.0
            Eyp = 0.0
            Ezp = 0.0

            wx = [cx1, cx2, cx3]
            wy = [cy1, cy2, cy3]
            wz = [cz1, cz2, cz3]

            for i in range(3):
                for j in range(3):
                    for k in range(3):
                        w = (wx[i] * wy[j] * wz[k]) / (8 * tot)
                        idx = flat(gx[i], gy[j], gz[k])

                        Exp += w * Ex[idx]
                        Eyp += w * Ey[idx]
                        Ezp += w * Ez[idx]

            if(testCase == 'penning'):
                #Add quadrupole external electric field
                Ex_ext = -(15 / L[0]) * (x - (L[0]/2))
                Ey_ext = -(15 / L[1]) * (y - (L[1]/2))
                Ez_ext =  (30 / L[2]) * (z - (L[2]/2))

            if return_Ep:
                Ep = cp.stack([Exp, Eyp, Ezp], axis=0)

            if QM is not None:
                if(testCase == 'penning'):
                    a = QM * cp.stack([(Exp + Ex_ext), (Eyp + Ey_ext), (Ezp + Ez_ext)], axis=0)
                else:
                    a = QM * cp.stack([Exp, Eyp, Ezp], axis=0)
        
        return rho, Ep, a
