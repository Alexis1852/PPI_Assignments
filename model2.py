"""
Model 2: Thermal profile (Rayleigh number + TBL + adiabats)
coupled with the Equation of State (EOS) for Mars.
- Computes Rayleigh numbers for each shell to classify conductive vs convective
- Builds 3 thermal profiles for Min / Mean / Max core center temperatures T(0)
- Couples T(r), P(r), g(r), and EOS density rho(P, T) iteratively
- Fits (r_c, rho_0_core) for each thermal scenario to observed M, R, and I/(M*R^2)
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from interior_propagator import (
    R_MARS,
    M_MARS_OBS,
    G_CONST,
    MOI_OBS,
    MOI_SIGMA,
    propagate_interior,
)

# =============================================================================
# Physical & Layer Parameters (Zharkov & Gudkova 2005 Tables 2-3; InSight)
# =============================================================================
DR_TARGET = 500.0            # radial step [m]
H_CRUST = 50e3               # Crustal thickness [m]
R_MOHO = R_MARS - H_CRUST    # 3339.5 km
P_OL_SP = 13.6e9             # Olivine -> beta/gamma-spinel pressure (Fe#=0.20) [Pa]

# Thermal boundary conditions & TBL thicknesses
T_SURF = 215.0               # Mean Martian surface temperature [K]
D_LITH = 450e3               # Conductive stagnant-lid lithosphere (top TBL) [m]
D_CMB_TBL = 100e3            # Bottom CMB thermal boundary layer thickness [m]
DT_CMB_TBL = 150.0           # Conductive temperature drop across bottom TBL [K]

# Layer EOS & thermal properties: (rho0 [kg/m^3], K_eff [Pa], alpha [1/K], T_ref [K], Cp [J/(kg*K)])
EOS_CRUST = dict(rho0=2900.0, K=75e9,  alpha=2.50e-5, T_ref=300.0,  Cp=1000.0)
EOS_UM    = dict(rho0=3380.0, K=160e9, alpha=3.00e-5, T_ref=300.0,  Cp=1200.0)
EOS_TZ    = dict(rho0=3700.0, K=210e9, alpha=2.50e-5, T_ref=300.0,  Cp=1200.0)
EOS_CORE  = dict(             K=190e9, alpha=6.50e-5, T_ref=1800.0, Cp=800.0)


def compute_rayleigh_table():
    """
    Calculate Rayleigh numbers for each Martian interior shell
    using Ra = (rho * alpha * g * dT * D^3) / (kappa * eta), kappa = k / (rho * Cp).
    """
    shells = [
        # Name, rho [kg/m^3], alpha [1/K], g [m/s^2], dT [K], D [m], k [W/mK], Cp [J/kgK], eta [Pa*s]
        ("Crust",                2900.0, 2.50e-5, 3.72,  150.0,   50e3,  2.5, 1000.0, 1e25),
        ("Stagnant Lithosphere", 3400.0, 2.66e-5, 3.65, 1400.0,  450e3,  3.5, 1200.0, 1e24),
        ("Convecting Mantle",    3650.0, 2.40e-5, 3.40,  400.0, 1200e3,  4.0, 1200.0, 1e21),
        ("Liquid Metallic Core", 6600.0, 6.50e-5, 1.60,  300.0, 1700e3, 40.0,  800.0, 1e-2),
    ]

    Ra_crit = 1e3
    print("=" * 94)
    print("RAYLEIGH NUMBER ANALYSIS BY SPHERICAL SHELL (Ra_crit ~ 10^3)")
    print("=" * 94)
    print(f"{'Layer':<22s} | {'D [km]':>7s} | {'dT [K]':>7s} | {'kappa [m^2/s]':>13s} | {'eta [Pa*s]':>10s} | {'Ra [-]':>11s} | {'Regime':<10s}")
    print("-" * 94)

    for name, rho, alpha, g, dT, D, k, Cp, eta in shells:
        kappa = k / (rho * Cp)
        Ra = (rho * alpha * g * dT * D**3) / (kappa * eta)
        regime = "Convective" if Ra > Ra_crit else "Conductive"
        print(f"{name:<22s} | {D/1e3:7.0f} | {dT:7.0f} | {kappa:13.3e} | {eta:10.1e} | {Ra:11.3e} | {regime:<10s}")
    print()


def build_thermal_profile(r, g, r_c, T_center):
    """
   Construct radial temperature profile T(r) from T(0) = T_center
    up to T(R) = T_SURF using:
      - Core (0 <= r <= r_c): adiabatic, dT/dr = -alpha_c * g * T / Cp_c
      - Bottom TBL (r_c < r <= r_c + D_CMB_TBL): linear conductive drop DT_CMB_TBL
      - Convecting Mantle (r_c + D_CMB_TBL < r <= R - D_LITH): mantle adiabat
      - Stagnant Lithosphere (R - D_LITH < r <= R): linear conductive profile to T_SURF
    """
    N = len(r)
    dr = r[1] - r[0]
    T = np.zeros(N, dtype=float)

    r_bot_tbl = r_c + D_CMB_TBL
    r_top_tbl = R_MARS - D_LITH

    # 1. Core adiabat (integrate outward from center r = 0 -> r_c)
    idx_core = np.where(r <= r_c)[0]
    T_curr = T_center
    for i in idx_core:
        T_curr = T_curr * (1.0 - (EOS_CORE["alpha"] * g[i] / EOS_CORE["Cp"]) * dr)
        T[i] = T_curr
    T_cmb = T[idx_core[-1]]

    # 2. Bottom CMB Thermal Boundary Layer (linear conductive drop)
    idx_btbl = np.where((r > r_c) & (r <= r_bot_tbl))[0]
    T_mantle_base = T_cmb - DT_CMB_TBL
    T[idx_btbl] = T_cmb - DT_CMB_TBL * (r[idx_btbl] - r_c) / D_CMB_TBL

    # 3. Convecting Mantle adiabat (integrate outward from r_bot_tbl -> r_top_tbl)
    idx_mantle = np.where((r > r_bot_tbl) & (r <= r_top_tbl))[0]
    T_curr = T_mantle_base
    for i in idx_mantle:
        # Use TZ expansivity below ~2290 km, UM expansivity above
        alpha_m = EOS_TZ["alpha"] if r[i] < (R_MARS - 1100e3) else EOS_UM["alpha"]
        T_curr = T_curr * (1.0 - (alpha_m * g[i] / EOS_UM["Cp"]) * dr)
        T[i] = T_curr
    T_lith_base = T[idx_mantle[-1]]

    # 4. Conductive Stagnant-Lid Lithosphere (linear profile to surface T_SURF)
    idx_lith = np.where(r > r_top_tbl)[0]
    T[idx_lith] = T_lith_base + (T_SURF - T_lith_base) * (r[idx_lith] - r_top_tbl) / D_LITH

    return T, T_cmb, T_lith_base


def eos_density(r, P, T, r_c, rho0_core):
    """
    Evaluate radial density rho(P, T) using the linearized EOS:
      rho = rho0 * (1 - alpha * (T - T_ref) + P / K)
    with dynamic olivine -> spinel phase transition at P >= 13.6 GPa.
    """
    rho = np.empty_like(r)

    mask_core  = r <= r_c
    mask_crust = r > R_MOHO
    mask_tz    = (~mask_core) & (~mask_crust) & (P >= P_OL_SP)
    mask_um    = (~mask_core) & (~mask_crust) & (P < P_OL_SP)

    rho[mask_core] = rho0_core * (
        1.0 - EOS_CORE["alpha"] * (T[mask_core] - EOS_CORE["T_ref"]) + P[mask_core] / EOS_CORE["K"]
    )
    rho[mask_tz] = EOS_TZ["rho0"] * (
        1.0 - EOS_TZ["alpha"] * (T[mask_tz] - EOS_TZ["T_ref"]) + P[mask_tz] / EOS_TZ["K"]
    )
    rho[mask_um] = EOS_UM["rho0"] * (
        1.0 - EOS_UM["alpha"] * (T[mask_um] - EOS_UM["T_ref"]) + P[mask_um] / EOS_UM["K"]
    )
    rho[mask_crust] = EOS_CRUST["rho0"] * (
        1.0 - EOS_CRUST["alpha"] * (T[mask_crust] - EOS_CRUST["T_ref"]) + P[mask_crust] / EOS_CRUST["K"]
    )

    return rho, mask_tz


def solve_eos_planet(r, dr, r_c, rho0_core, T_center, max_iter=25, tol=1e-3):
    """
    Self-consistent inner iteration loop:
      rho -> (M, g, P) -> T(r) -> EOS rho(P, T) -> repeat until converged.
    """
    # Initial guess for density
    rho = np.where(r <= r_c, rho0_core, np.where(r > R_MOHO, 2900.0, 3550.0))

    for it in range(max_iter):
        M, g, P, moi = propagate_interior(r, rho, dr, G=G_CONST, vectorized=True)
        T, T_cmb, T_lith = build_thermal_profile(r, g, r_c, T_center)
        rho_new, mask_tz = eos_density(r, P, T, r_c, rho0_core)

        max_diff = np.max(np.abs(rho_new - rho))
        # Mild under-relaxation guarantees smooth convergence across the P=13.6 GPa jump
        rho = 0.7 * rho_new + 0.3 * rho
        if max_diff < tol:
            break

    M, g, P, moi = propagate_interior(r, rho, dr, G=G_CONST, vectorized=True)
    T, T_cmb, T_lith = build_thermal_profile(r, g, r_c, T_center)
    return {
        "r_c": r_c,
        "rho0_core": rho0_core,
        "T_center": T_center,
        "T_cmb": T_cmb,
        "T_lith": T_lith,
        "rho": rho,
        "M": M,
        "g": g,
        "P": P,
        "T": T,
        "moi": moi,
        "mask_tz": mask_tz,
        "iters": it + 1,
    }


def fit_model2_scenario(r, dr, T_center, r_c_init=1750e3, rho0_c_init=5300.0):
    """
    2D Newton-finite-difference solver adjusting (r_c, rho0_core) so that
    the converged EOS planet satisfies M(R) = M_MARS_OBS and I/(MR^2) = MOI_OBS.
    """
    r_c = r_c_init
    rho0_c = rho0_c_init

    for outer in range(15):
        base = solve_eos_planet(r, dr, r_c, rho0_c, T_center)
        f1 = (base["M"][-1] - M_MARS_OBS) / M_MARS_OBS
        f2 = (base["moi"] - MOI_OBS) / MOI_OBS

        if abs(f1) < 1e-6 and abs(f2) < 1e-5:
            break

        # Finite-difference Jacobian
        d_rc = 2000.0     # 2 km perturbation
        d_rho = 20.0      # 20 kg/m^3 perturbation

        p_rc = solve_eos_planet(r, dr, r_c + d_rc, rho0_c, T_center)
        p_rh = solve_eos_planet(r, dr, r_c, rho0_c + d_rho, T_center)

        J = np.array([
            [((p_rc["M"][-1] - base["M"][-1]) / M_MARS_OBS) / d_rc,
             ((p_rh["M"][-1] - base["M"][-1]) / M_MARS_OBS) / d_rho],
            [((p_rc["moi"]   - base["moi"])   / MOI_OBS)    / d_rc,
             ((p_rh["moi"]   - base["moi"])   / MOI_OBS)    / d_rho],
        ])

        step = -np.linalg.solve(J, np.array([f1, f2]))
        # Damping guard for stability
        r_c += np.clip(step[0], -120e3, 120e3)
        rho0_c += np.clip(step[1], -400.0, 400.0)

    # Snap r_c to nearest grid node and do final mass-matching refinement on rho0_c
    r_c = r[np.argmin(np.abs(r - r_c))]
    for _ in range(6):
        res = solve_eos_planet(r, dr, r_c, rho0_c, T_center)
        f1 = res["M"][-1] - M_MARS_OBS
        if abs(f1) / M_MARS_OBS < 1e-6:
            break
        res_p = solve_eos_planet(r, dr, r_c, rho0_c + 10.0, T_center)
        dM_drho = (res_p["M"][-1] - res["M"][-1]) / 10.0
        rho0_c -= f1 / dM_drho

    return solve_eos_planet(r, dr, r_c, rho0_c, T_center)


def main():
    out_dir = Path(__file__).resolve().parent

    # 1. Rayleigh number check
    compute_rayleigh_table()

    # Radial grid at verified step size (dr = 500 m)
    N = int(round(R_MARS / DR_TARGET))
    dr = R_MARS / N
    r = np.arange(1, N + 1, dtype=float) * dr

    # 2. Fit Cold / Nominal / Hot thermal scenarios
    scenarios = [
        ("M2-Cold",    2000.0, "--", "tab:blue"),
        ("M2-Nominal", 2300.0, "-",  "black"),
        ("M2-Hot",     2600.0, "-.", "tab:red"),
    ]

    results = {}
    print("=" * 108)
    print("MODEL 2: CONVERGED EOS MARS PROFILES FITTED TO M, R, AND I/(MR^2)")
    print("=" * 108)
    print(
        f"{'Scenario':<11s} | {'T(0)[K]':>7s} | {'T_CMB':>6s} | {'r_c[km]':>7s} | "
        f"{'rho0_c':>7s} | {'rho_c_avg':>9s} | {'M_err[%]':>8s} | {'I/MR^2':>8s} | "
        f"{'P_CMB':>6s} | {'P_c[GPa]':>8s} | {'z_TZ[km]':>8s}"
    )
    print("-" * 108)

    summary_rows = []
    for name, T0, _, _ in scenarios:
        res = fit_model2_scenario(r, dr, T_center=T0)
        results[name] = res

        m_err_pct = (res["M"][-1] - M_MARS_OBS) / M_MARS_OBS * 100.0
        p_cmb = np.interp(res["r_c"], r, res["P"]) / 1e9
        p_c = res["P"][0] / 1e9
        rho_c_avg = np.mean(res["rho"][r <= res["r_c"]])
        tz_indices = np.where(res["mask_tz"])[0]
        z_tz = (R_MARS - r[tz_indices[-1]]) / 1e3 if len(tz_indices) > 0 else np.nan

        print(
            f"{name:<11s} | {T0:7.0f} | {res['T_cmb']:6.0f} | {res['r_c']/1e3:7.1f} | "
            f"{res['rho0_core']:7.1f} | {rho_c_avg:9.1f} | {m_err_pct:8.5f} | {res['moi']:8.5f} | "
            f"{p_cmb:6.2f} | {p_c:8.2f} | {z_tz:8.1f}"
        )
        summary_rows.append(
            [T0, res["T_cmb"], res["T_lith"], res["r_c"] / 1e3, res["rho0_core"],
             rho_c_avg, res["M"][-1], res["moi"], p_cmb, p_c, z_tz]
        )

    # Save summary CSV & full radial profiles for comparison
    np.savetxt(
        out_dir / "model2_summary.csv",
        np.array(summary_rows),
        delimiter=",",
        header="T_center_K,T_CMB_K,T_lith_K,r_c_km,rho0_core_kg_m3,rho_core_avg_kg_m3,M_kg,MoI,P_CMB_GPa,P_center_GPa,z_TZ_km",
        comments="",
    )
    np.savez(
        out_dir / "model2_profiles.npz",
        r=r, dr=dr,
        rho_cold=results["M2-Cold"]["rho"],       g_cold=results["M2-Cold"]["g"],
        P_cold=results["M2-Cold"]["P"],           T_cold=results["M2-Cold"]["T"],
        M_cold=results["M2-Cold"]["M"],           rc_cold=results["M2-Cold"]["r_c"],
        rho_nom=results["M2-Nominal"]["rho"],     g_nom=results["M2-Nominal"]["g"],
        P_nom=results["M2-Nominal"]["P"],         T_nom=results["M2-Nominal"]["T"],
        M_nom=results["M2-Nominal"]["M"],         rc_nom=results["M2-Nominal"]["r_c"],
        rho_hot=results["M2-Hot"]["rho"],         g_hot=results["M2-Hot"]["g"],
        P_hot=results["M2-Hot"]["P"],             T_hot=results["M2-Hot"]["T"],
        M_hot=results["M2-Hot"]["M"],             rc_hot=results["M2-Hot"]["r_c"],
    )

    # =========================================================================
    # Figure 1: Thermal Profiles with Regime Annotations
    # =========================================================================
    plt.rcParams.update({"font.size": 10.5})
    fig1, ax = plt.subplots(figsize=(6.8, 5.2))

    for name, T0, ls, col in scenarios:
        res = results[name]
        ax.plot(res["T"], r / 1e3, ls=ls, color=col, lw=2.0,
                label=f"{name} ($T(0)={T0:.0f}$ K, $r_c={res['r_c']/1e3:.0f}$ km)")

    # Shade thermal regimes for nominal model
    rc_nom_km = results["M2-Nominal"]["r_c"] / 1e3
    ax.axhspan((R_MARS - D_LITH) / 1e3, R_MARS / 1e3, color="tab:gray", alpha=0.14, label="Conductive Lithosphere (Top TBL)")
    ax.axhspan(rc_nom_km, rc_nom_km + D_CMB_TBL / 1e3, color="tab:orange", alpha=0.18, label="Bottom CMB TBL")
    ax.axhline(rc_nom_km, color="k", ls=":", lw=1.0)

    ax.text(2350, (R_MARS - 0.5 * D_LITH) / 1e3, "Conductive Lid", fontsize=9, color="0.3", ha="right")
    ax.text(2350, 2350, "Convecting Mantle\n(Adiabat)", fontsize=9, color="0.2", ha="right")
    ax.text(1050, 850, "Convecting Liquid Core\n(Adiabat)", fontsize=9, color="0.2", ha="center")

    ax.set_xlabel("Temperature $T$ (K)")
    ax.set_ylabel("Radius $r$ (km)")
    ax.set_ylim(0, R_MARS / 1e3)
    ax.set_xlim(0, 2750)
 #   ax.set_title("Model 2: Martian Thermal Profiles (Min / Nominal / Max $T(0)$)")
    ax.grid(True, alpha=0.35)
    ax.legend(loc="lower left", fontsize=8.5)
    fig1.tight_layout()
    fig1.savefig(out_dir / "model2_thermal.pdf", dpi=300)

    # =========================================================================
    # Figure 2: Full 1D Profiles (Density, Gravity, Pressure, Temperature)
    # =========================================================================
    fig2, axes = plt.subplots(1, 4, figsize=(14.0, 4.5), sharey=True)

    for name, T0, ls, col in scenarios:
        res = results[name]
        lbl = f"{name} ($r_c$={res['r_c']/1e3:.0f} km)"
        axes[0].plot(res["rho"], r / 1e3, ls=ls, color=col, lw=1.9, label=lbl)
        axes[1].plot(res["g"], r / 1e3, ls=ls, color=col, lw=1.9)
        axes[2].plot(res["P"] / 1e9, r / 1e3, ls=ls, color=col, lw=1.9)
        axes[3].plot(res["T"], r / 1e3, ls=ls, color=col, lw=1.9)

    axes[0].set_xlabel(r"Density $\rho$ (kg/m$^3$)")
    axes[0].set_ylabel("Radius $r$ (km)")
    axes[0].legend(loc="lower right", fontsize=8.0)

    axes[1].set_xlabel(r"Gravity $g$ (m/s$^2$)")
    axes[2].set_xlabel("Pressure $P$ (GPa)")
    axes[3].set_xlabel("Temperature $T$ (K)")

    for ax in axes:
        ax.grid(True, alpha=0.35)
        ax.set_ylim(0, R_MARS / 1e3)

 #   fig2.suptitle("Model 2: Self-Consistent Thermal + EOS Profiles of Mars (Fitted to $M, R, I/MR^2$)", fontsize=12)
    fig2.tight_layout()
    fig2.savefig(out_dir / "model2_profiles.pdf", dpi=300)

    print(f"\nSaved Model 2 plots and data to: {out_dir}")
    plt.show()


if __name__ == "__main__":
    main()