"""
1D Euler integrator for planetary interior structure.
Adapted from IntegrateInterior.m (AE4893) for arbitrary radial density rho(r).
"""

import numpy as np

# Modern Mars InSight physical constants
# R: IAU/MOLA mean radius (Archinal et al., 2018)
# GM: MRO120D/F gravity field (Konopliv et al., 2016)
# G: CODATA 2018/2022 gravitational constant
# MoI: Normalized mean moment of inertia I/(M*R^2) (Konopliv et al., 2020)
R_MARS = 3389.5e3              # Mean radius [m] (± 0.2e3 m)
GM_MARS = 4.2828375214e13      # Gravitational parameter [m^3 s^-2]
G_CONST = 6.67430e-11          # Gravitational constant [m^3 kg^-1 s^-2]
M_MARS_OBS = GM_MARS / G_CONST # Self-consistent mass ≈ 6.41691e23 [kg]
MOI_OBS = 0.3634               # Observed mean I / (M*R^2) [-]
MOI_SIGMA = 0.00006            # Uncertainty (1-sigma) [-]

def propagate_interior(r, rho, dr, G=G_CONST, vectorized=False):
    """
    Propagate enclosed mass, gravity, hydrostatic pressure, and normalized
    moment of inertia using 1st-order upward/downward Euler integration.

    Parameters
    ----------
    r : np.ndarray
        Radial grid vector [m], from dr to R (length N, constant step dr).
    rho : np.ndarray
        Density profile [kg/m^3] at each radius r (length N).
    dr : float
        Radial step size [m].
    G : float, optional
        Gravitational constant [m^3 kg^-1 s^-2].
    vectorized : bool, optional
        If True, uses np.cumsum (mathematically identical to the Euler loops,
        but ~100x faster for large grid sweeps in Model 1).

    Returns
    -------
    M_arr : np.ndarray
        Enclosed mass profile M(r) [kg].
    g_arr : np.ndarray
        Gravity profile g(r) [m/s^2].
    P_arr : np.ndarray
        Hydrostatic pressure profile P(r) [Pa].
    moi_factor : float
        Normalized moment of inertia I / (M * R^2) [-].
    """
    r = np.asarray(r, dtype=float)
    rho = np.asarray(rho, dtype=float)
    N = len(r)

    if vectorized:
        # Upward Euler sums: M(r), g(r), I
        M_arr = np.cumsum(4.0 * np.pi * rho * (r ** 2) * dr)
        g_arr = G * M_arr / (r ** 2)
        I_total = np.sum((8.0 / 3.0) * np.pi * rho * (r ** 4) * dr)
        moi_factor = I_total / (M_arr[-1] * (r[-1] ** 2))

        # Downward Euler sum: P(r) with P(R) = 0
        P_arr = np.cumsum((rho * g_arr * dr)[::-1])[::-1]
        return M_arr, g_arr, P_arr, moi_factor

    M_arr = np.zeros(N, dtype=float)
    g_arr = np.zeros(N, dtype=float)
    P_arr = np.zeros(N, dtype=float)

    # 1. Upward integration (r = dr -> R): Mass, Gravity, Moment of Inertia
    M0 = 0.0
    I0 = 0.0
    for i in range(N):
        r_i = r[i]
        rho_i = rho[i]

        M = M0 + 4.0 * np.pi * rho_i * (r_i ** 2) * dr
        g = G * M / (r_i ** 2)
        I = I0 + (8.0 / 3.0) * np.pi * rho_i * (r_i ** 4) * dr

        M_arr[i] = M
        g_arr[i] = g

        M0 = M
        I0 = I

    moi_factor = I0 / (M_arr[-1] * (r[-1] ** 2))

    # 2. Downward integration (r = R -> dr): Hydrostatic Pressure
    p0 = 0.0  # Surface pressure (~600 Pa on Mars is negligible compared to GPa)
    for i in range(N - 1, -1, -1):
        p = p0 + rho[i] * g_arr[i] * dr
        P_arr[i] = p
        p0 = p

    return M_arr, g_arr, P_arr, moi_factor
