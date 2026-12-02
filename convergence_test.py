"""
Analytical verification and step-size (dr) convergence test
for the 1D Euler planetary interior propagator (Homogeneous Mars).
"""

from pathlib import Path
import time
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


def main():
    out_dir = Path(__file__).resolve().parent

    # Equivalent homogeneous density for Mars
    rho_0 = M_MARS_OBS / ((4.0 / 3.0) * np.pi * R_MARS ** 3)

    # Exact analytical solutions for a homogeneous sphere
    M_ana = (4.0 / 3.0) * np.pi * (R_MARS ** 3) * rho_0
    g_ana_s = G_CONST * M_ana / (R_MARS ** 2)
    Pc_ana = (2.0 / 3.0) * np.pi * G_CONST * (rho_0 ** 2) * (R_MARS ** 2)
    moi_ana = 0.4

    print("Homogeneous Mars Analytical Reference:")
    print(
        f"  rho_0 = {rho_0:.2f} kg/m^3 | M = {M_ana:.5e} kg | "
        f"g(R) = {g_ana_s:.4f} m/s^2 | Pc = {Pc_ana / 1e9:.4f} GPa | "
        f"I/MR^2 = {moi_ana:.4f}\n"
    )

    # Step-size convergence study
    dr_targets = np.array(
        [100e3, 50e3, 20e3, 10e3, 5e3, 2e3, 1e3, 500, 200, 100, 50, 10]
    )

    dr_actual = np.zeros(len(dr_targets))
    err_M = np.zeros(len(dr_targets))
    err_g = np.zeros(len(dr_targets))
    err_Pc = np.zeros(len(dr_targets))
    err_moi = np.zeros(len(dr_targets))
    t_run = np.zeros(len(dr_targets))

    header = (
        f"{'dr [km]':>10s} | {'N':>7s} | {'Err M [%]':>10s} | "
        f"{'Err g [%]':>10s} | {'Err Pc [%]':>10s} | {'Err MoI [%]':>11s} | {'Time [ms]':>9s}"
    )
    print(header)
    print("-" * len(header))

    for k, dr_t in enumerate(dr_targets):
        N = int(round(R_MARS / dr_t))
        dr = R_MARS / N
        r = np.arange(1, N + 1, dtype=float) * dr
        rho = np.full(N, rho_0, dtype=float)

        t0 = time.perf_counter()
        M_num, g_num, P_num, moi_num = propagate_interior(
            r, rho, dr, G=G_CONST, vectorized=False
        )
        t_run[k] = (time.perf_counter() - t0) * 1e3

        dr_actual[k] = dr
        err_M[k] = abs(M_num[-1] - M_ana) / M_ana * 100.0
        err_g[k] = abs(g_num[-1] - g_ana_s) / g_ana_s * 100.0
        err_Pc[k] = abs(P_num[0] - Pc_ana) / Pc_ana * 100.0
        err_moi[k] = abs(moi_num - moi_ana) / moi_ana * 100.0

        print(
            f"{dr / 1e3:10.4f} | {N:7d} | {err_M[k]:10.5f} | "
            f"{err_g[k]:10.5f} | {err_Pc[k]:10.5f} | {err_moi[k]:11.5f} | {t_run[k]:9.2f}"
        )

    # -------------------------------------------------------------------------
    # Figure 1: Log-Log Convergence Plot
    # -------------------------------------------------------------------------
    plt.rcParams.update({"font.size": 11})
    fig1, ax = plt.subplots(figsize=(7.2, 4.8))

    ax.loglog(dr_actual / 1e3, err_Pc, "-ko", lw=1.8, ms=5, label=r"Central Pressure $P_c$")
    ax.loglog(
        dr_actual / 1e3, err_M, "-bs", lw=1.8, ms=5, label=r"Total Mass $M$ & Surface Gravity $g(R)$"
    )
    ax.loglog(dr_actual / 1e3, err_moi, "-r^", lw=1.8, ms=5, label=r"MoI Factor $I/(MR^2)$")

    # Reference O(dr) first-order Euler slope
    ref_line = (dr_actual / R_MARS) * 100.0
    ax.loglog(dr_actual / 1e3, ref_line, "--", color="0.5", lw=1.2, label=r"$\mathcal{O}(\Delta r)$ reference slope")

    # Observational MoI uncertainty benchmark (~0.0165%)
    moi_rel_sigma = (MOI_SIGMA / MOI_OBS) * 100.0
    ax.axhline(moi_rel_sigma, ls=":", color="tab:purple", lw=1.4)
    ax.text(
        dr_actual[-1] / 1e3 * 1.15, moi_rel_sigma * 1.15,
        rf"Observed $I/(MR^2)$ $1\sigma$ uncertainty ($\pm${moi_rel_sigma:.3f}%)",
        color="tab:purple", fontsize=9, va="bottom",
    )

    ax.set_xlabel(r"Radial step size $\Delta r$ (km)")
    ax.set_ylabel("Relative error (%)")
    ax.set_title("Euler Integrator Convergence Test (Homogeneous Mars)")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="upper left", fontsize=9.5)
    fig1.tight_layout()
    fig1.savefig(out_dir / "step2_convergence.png", dpi=300)

    # -------------------------------------------------------------------------
    # Figure 2: Analytical vs Numerical 1D Profiles at Chosen Step Size (500 m)
    # -------------------------------------------------------------------------
    dr_chosen_target = 500.0
    N_sel = int(round(R_MARS / dr_chosen_target))
    dr_sel = R_MARS / N_sel
    r_sel = np.arange(1, N_sel + 1, dtype=float) * dr_sel
    rho_sel = np.full(N_sel, rho_0, dtype=float)

    M_sel, g_sel, P_sel, moi_sel = propagate_interior(r_sel, rho_sel, dr_sel, G=G_CONST)

    M_ana_r = (4.0 / 3.0) * np.pi * rho_0 * (r_sel ** 3)
    g_ana_r = (4.0 / 3.0) * np.pi * G_CONST * rho_0 * r_sel
    P_ana_r = (2.0 / 3.0) * np.pi * G_CONST * (rho_0 ** 2) * (R_MARS ** 2 - r_sel ** 2)

    fig2, axes = plt.subplots(2, 2, figsize=(8.5, 6.5))

    axes[0, 0].plot(M_sel / 1e23, r_sel / 1e3, "b-", lw=2.2, label="Euler")
    axes[0, 0].plot(M_ana_r / 1e23, r_sel / 1e3, "k--", lw=1.4, label="Analytical")
    axes[0, 0].set_xlabel(r"Enclosed Mass ($10^{23}$ kg)")
    axes[0, 0].set_ylabel("Radius (km)")
    axes[0, 0].legend(loc="lower right")
    axes[0, 0].grid(True, alpha=0.35)

    axes[0, 1].plot(g_sel, r_sel / 1e3, "r-", lw=2.2, label="Euler")
    axes[0, 1].plot(g_ana_r, r_sel / 1e3, "k--", lw=1.4, label="Analytical")
    axes[0, 1].set_xlabel(r"Gravity (m/s$^2$)")
    axes[0, 1].set_ylabel("Radius (km)")
    axes[0, 1].legend(loc="lower right")
    axes[0, 1].grid(True, alpha=0.35)

    axes[1, 0].plot(P_sel / 1e9, r_sel / 1e3, "k-", lw=2.2, label="Euler")
    axes[1, 0].plot(P_ana_r / 1e9, r_sel / 1e3, "c--", lw=1.4, label="Analytical")
    axes[1, 0].set_xlabel("Pressure (GPa)")
    axes[1, 0].set_ylabel("Radius (km)")
    axes[1, 0].legend(loc="upper right")
    axes[1, 0].grid(True, alpha=0.35)

    axes[1, 1].plot(rho_sel, r_sel / 1e3, "g-", lw=2.2)
    axes[1, 1].set_xlabel(r"Density (kg/m$^3$)")
    axes[1, 1].set_ylabel("Radius (km)")
    axes[1, 1].set_xlim(3500, 4500)
    axes[1, 1].grid(True, alpha=0.35)

    fig2.suptitle(
        rf"Homogeneous Mars Verification ($\Delta r = {dr_sel / 1e3:.2f}$ km, "
        rf"$I/MR^2 = {moi_sel:.5f}$)",
        fontsize=12.5,
    )
    fig2.tight_layout()
    fig2.savefig(out_dir / "step2_profiles.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()