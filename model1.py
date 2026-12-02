"""
Model 1: Multi-layered homogeneous density model of Mars.
- 4 layers: Crust, Upper Mantle, Transition Zone, Liquid Metallic Core
- Sensitivity of Mass and MoI to core radius (r_c) and core density (rho_c)
- 3 observation-fitting models (Min / Mean / Max core radius)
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

# Fixed geometric & layer parameters (from literature)
DR_TARGET = 500.0            # Verified step size from Step 2 [m]
H_CRUST = 50e3               # Mean crustal thickness [m]
D_TRANSITION = 1000e3        # Olivine -> wadsleyite/ringwoodite depth [m]
R_MOHO = R_MARS - H_CRUST    # 3339.5 km
R_TZ = R_MARS - D_TRANSITION # 2339.5 km

RHO_CRUST = 2900.0           # Consolidated basalt + porous regolith [kg/m^3]
RHO_TZ = 3950.0              # Transition zone average density [kg/m^3]


def build_4layer_density(r, r_c, rho_c, rho_um, rho_tz=RHO_TZ, rho_cr=RHO_CRUST):
    """Construct piecewise-constant 4-layer density array rho(r)."""
    rho = np.empty_like(r)
    rho[r <= r_c] = rho_c
    rho[(r > r_c) & (r <= R_TZ)] = rho_tz
    rho[(r > R_TZ) & (r <= R_MOHO)] = rho_um
    rho[r > R_MOHO] = rho_cr
    return rho


def fit_core_to_observations(r, dr, rho_um, r_c_min=1300e3, r_c_max=2100e3):
    """
    For a given upper-mantle density rho_um (with fixed crust & TZ), find the
    discrete core radius r_c on grid `r` and core density rho_c such that the
    Euler-propagated planet matches M_MARS_OBS (exact) and MOI_OBS (closest).
    """
    # Precompute mass & MoI contributions of the non-core layers for any candidate r_c
    candidate_indices = np.where((r >= r_c_min) & (r <= r_c_max))[0]

    best_err = np.inf
    best_result = None

    # Shell geometric weights for Euler sums
    dV = 4.0 * np.pi * (r ** 2) * dr
    dJ = (8.0 / 3.0) * np.pi * (r ** 4) * dr

    # Base density profile with core temporarily set to 0
    rho_base = build_4layer_density(r, r_c=0.0, rho_c=0.0, rho_um=rho_um)

    for idx in candidate_indices:
        r_c = r[idx]

        # Non-core mass (shells i > idx) and core Euler volume (shells i <= idx)
        M_non_core = np.sum(rho_base[idx + 1 :] * dV[idx + 1 :])
        V_core = np.sum(dV[: idx + 1])

        # Exact rho_c that hits M_MARS_OBS
        rho_c = (M_MARS_OBS - M_non_core) / V_core

        # Corresponding Euler MoI factor
        I_total = rho_c * np.sum(dJ[: idx + 1]) + np.sum(
            rho_base[idx + 1 :] * dJ[idx + 1 :]
        )
        moi = I_total / (M_MARS_OBS * R_MARS ** 2)

        err = abs(moi - MOI_OBS)
        if err < best_err:
            best_err = err
            best_result = (r_c, rho_c)

    r_c_fit, rho_c_fit = best_result
    rho_fit = build_4layer_density(r, r_c_fit, rho_c_fit, rho_um)
    M_arr, g_arr, P_arr, moi_fit = propagate_interior(
        r, rho_fit, dr, G=G_CONST, vectorized=True
    )
    return {
        "r_c": r_c_fit,
        "rho_c": rho_c_fit,
        "rho_um": rho_um,
        "rho": rho_fit,
        "M": M_arr,
        "g": g_arr,
        "P": P_arr,
        "moi": moi_fit,
    }


def main():
    out_dir = Path(__file__).resolve().parent

    # Radial grid at verified Step 2 resolution (dr = 500 m)
    N = int(round(R_MARS / DR_TARGET))
    dr = R_MARS / N
    r = np.arange(1, N + 1, dtype=float) * dr

    # =========================================================================
    # 1. Fit 3 Models to Observations (Min / Mean / Max Core Radius)
    #    Varying upper-mantle density across Zharkov & Gudkova Fe# = 0.22 / 0.20 / 0.18
    # =========================================================================
    scenarios = [
        ("M1-Min (Fe#≈0.22)",  3470.0),
        ("M1-Mean (Fe#≈0.20)", 3450.0),
        ("M1-Max (Fe#≈0.18)",  3430.0),
    ]

    models = {}
    print("=" * 98)
    print("MODEL 1: 4-LAYER HOMOGENEOUS MARS — FITTING OBSERVATIONS (R, M, I/MR^2)")
    print(f"Targets: R = {R_MARS/1e3:.1f} km | M = {M_MARS_OBS:.5e} kg | I/MR^2 = {MOI_OBS:.4f} ± {MOI_SIGMA:.5f}")
    print("=" * 98)
    print(
        f"{'Model':<19s} | {'rho_um':>7s} | {'r_c [km]':>8s} | {'rho_c':>7s} | "
        f"{'M_err [%]':>9s} | {'I/MR^2':>8s} | {'P_CMB [GPa]':>11s} | {'P_c [GPa]':>9s} | {'g(R)':>6s}"
    )
    print("-" * 98)

    summary_rows = []
    for label, rho_um in scenarios:
        res = fit_core_to_observations(r, dr, rho_um)
        models[label] = res

        m_err_pct = (res["M"][-1] - M_MARS_OBS) / M_MARS_OBS * 100.0
        p_cmb_gpa = np.interp(res["r_c"], r, res["P"]) / 1e9
        p_c_gpa = res["P"][0] / 1e9
        g_surf = res["g"][-1]

        print(
            f"{label:<19s} | {rho_um:7.1f} | {res['r_c']/1e3:8.2f} | {res['rho_c']:7.1f} | "
            f"{m_err_pct:9.5f} | {res['moi']:8.5f} | {p_cmb_gpa:11.2f} | {p_c_gpa:9.2f} | {g_surf:6.3f}"
        )
        summary_rows.append(
            [rho_um, res["r_c"] / 1e3, res["rho_c"], res["M"][-1], res["moi"], p_cmb_gpa, p_c_gpa, g_surf]
        )

    # Save summary table & full profiles for Step 8 comparison
    np.savetxt(
        out_dir / "model1_summary.csv",
        np.array(summary_rows),
        delimiter=",",
        header="rho_um_kg_m3,r_c_km,rho_c_kg_m3,M_kg,MoI,P_CMB_GPa,P_center_GPa,g_surf_m_s2",
        comments="",
    )
    m_min = models["M1-Min (Fe#≈0.22)"]
    m_mean = models["M1-Mean (Fe#≈0.20)"]
    m_max = models["M1-Max (Fe#≈0.18)"]
    np.savez(
        out_dir / "model1_profiles.npz",
        r=r,
        dr=dr,
        rho_min=m_min["rho"],   g_min=m_min["g"],   P_min=m_min["P"],   M_min=m_min["M"],   rc_min=m_min["r_c"],
        rho_mean=m_mean["rho"], g_mean=m_mean["g"], P_mean=m_mean["P"], M_mean=m_mean["M"], rc_mean=m_mean["r_c"],
        rho_max=m_max["rho"],   g_max=m_max["g"],   P_max=m_max["P"],   M_max=m_max["M"],   rc_max=m_max["r_c"],
    )

    # =========================================================================
    # 2. Sensitivity Analysis of Least Well-Known Parameter: Core Radius r_c
    #    (plus 2D trade-off with Core Density rho_c around M1-Mean)
    # =========================================================================
    rc_nom = m_mean["r_c"]
    rhoc_nom = m_mean["rho_c"]
    rhoum_nom = m_mean["rho_um"]

    # 1D sweep: vary r_c from 1400 to 2000 km with rho_c fixed at nominal
    rc_sweep = np.linspace(1400e3, 2000e3, 61)
    M_vs_rc = np.zeros_like(rc_sweep)
    MoI_vs_rc = np.zeros_like(rc_sweep)

    for k, rc_val in enumerate(rc_sweep):
        rho_tmp = build_4layer_density(r, rc_val, rhoc_nom, rhoum_nom)
        M_tmp, _, _, moi_tmp = propagate_interior(r, rho_tmp, dr, G=G_CONST, vectorized=True)
        M_vs_rc[k] = M_tmp[-1]
        MoI_vs_rc[k] = moi_tmp

    # Print numerical local sensitivities at nominal point
    dM_drc = np.gradient(M_vs_rc / M_MARS_OBS * 100.0, rc_sweep / 1e3)
    dMoI_drc = np.gradient(MoI_vs_rc, rc_sweep / 1e3)
    idx_nom = np.argmin(np.abs(rc_sweep - rc_nom))
    print("\nLocal 1D Sensitivities around M1-Mean (at fixed rho_c = {:.1f} kg/m^3):".format(rhoc_nom))
    print(f"  d(M/M_(obs)/dr_c = {dM_drc[idx_nom]:+.4f} % per km  (i.e. {dM_drc[idx_nom]*100:+.2f} % per 100 km)")
    print(f"  d(I/MR^2)/dr_c  = {dMoI_drc[idx_nom]:+.6f} per km  (i.e. {dMoI_drc[idx_nom]*100:+.4f} per 100 km)")

    # 2D grid: (r_c, rho_c) at nominal mantle density rho_um = 3450 kg/m^3
    rc_grid = np.linspace(1450e3, 1950e3, 51)
    rhoc_grid = np.linspace(5500.0, 8000.0, 51)
    RC, RHOC = np.meshgrid(rc_grid, rhoc_grid)
    M_2d = np.zeros_like(RC)
    MoI_2d = np.zeros_like(RC)

    for i in range(RC.shape[0]):
        for j in range(RC.shape[1]):
            rho_tmp = build_4layer_density(r, RC[i, j], RHOC[i, j], rhoum_nom)
            M_tmp, _, _, moi_tmp = propagate_interior(r, rho_tmp, dr, G=G_CONST, vectorized=True)
            M_2d[i, j] = M_tmp[-1] / M_MARS_OBS
            MoI_2d[i, j] = moi_tmp

    # =========================================================================
    # Figure 1: Sensitivity Analysis (1D + 2D Contour Trade-off)
    # =========================================================================
    plt.rcParams.update({"font.size": 10.5})
    fig1, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))

    # Panel A: Mass vs Core Radius
    ax = axes[0]
    ax.plot(rc_sweep / 1e3, M_vs_rc / 1e23, "b-", lw=2)
    ax.axhline(M_MARS_OBS / 1e23, color="k", ls="--", lw=1.2, label=r"$M_{\mathrm{obs}}$")
    ax.axvline(rc_nom / 1e3, color="tab:gray", ls=":", lw=1.2)
    ax.plot(rc_nom / 1e3, M_MARS_OBS / 1e23, "ro", ms=6, label="M1-Mean")
    ax.set_xlabel(r"Core radius $r_c$ (km)")
    ax.set_ylabel(r"Total Mass ($10^{23}$ kg)")
    ax.set_title(r"(a) Mass Sensitivity (fixed $\rho_c$)")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=9)

    # Panel B: MoI vs Core Radius
    ax = axes[1]
    ax.plot(rc_sweep / 1e3, MoI_vs_rc, "r-", lw=2)
    ax.axhline(MOI_OBS, color="k", ls="--", lw=1.2, label=r"$(I/MR^2)_{\mathrm{obs}}$")
    ax.axhspan(MOI_OBS - 5 * MOI_SIGMA, MOI_OBS + 5 * MOI_SIGMA, color="k", alpha=0.12)
    ax.axvline(rc_nom / 1e3, color="tab:gray", ls=":", lw=1.2)
    ax.plot(rc_nom / 1e3, m_mean["moi"], "ro", ms=6, label="M1-Mean")
    ax.set_xlabel(r"Core radius $r_c$ (km)")
    ax.set_ylabel(r"MoI factor $I/(MR^2)$")
    ax.set_title(r"(b) MoI Sensitivity (fixed $\rho_c$)")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=9)

    # Panel C: 2D (r_c, rho_c) Degeneracy & Intersection
    ax = axes[2]
    cs_m = ax.contour(RC / 1e3, RHOC, M_2d, levels=[0.95, 0.98, 1.00, 1.02, 1.05], colors="tab:blue", linewidths=1.2)
    ax.clabel(cs_m, fmt=r"$M/M_{\mathrm{obs}}$=%.2f", fontsize=8)
    ax.contour(RC / 1e3, RHOC, M_2d, levels=[1.00], colors="tab:blue", linewidths=2.5)

    cs_i = ax.contour(RC / 1e3, RHOC, MoI_2d, levels=[0.355, 0.360, MOI_OBS, 0.368, 0.372], colors="tab:red", linestyles="--", linewidths=1.2)
    ax.clabel(cs_i, fmt=r"$I/(MR^2)_{\mathrm{obs}}$=%.3f", fontsize=8)
    ax.contour(RC / 1e3, RHOC, MoI_2d, levels=[MOI_OBS], colors="tab:red", linewidths=2.5)

    # Plot the 3 fitted models on the trade-off plane
    markers = [("M1-Min (Fe#≈0.22)", "v", "tab:green"),
               ("M1-Mean (Fe#≈0.20)", "o", "black"),
               ("M1-Max (Fe#≈0.18)", "^", "tab:orange")]
    for lbl, mk, col in markers:
        res = models[lbl]
        ax.plot(res["r_c"] / 1e3, res["rho_c"], marker=mk, color=col, ms=7.5, ls="none", label=lbl.split(" ")[0], zorder=5)

    ax.set_xlabel(r"Core radius $r_c$ (km)")
    ax.set_ylabel(r"Core density $\rho_c$ (kg/m$^3$)")
    ax.set_title(r"(c) $(r_c, \rho_c)$ Fit Contours (blue=$M$, red=$I^*$)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5)

    fig1.tight_layout()
    fig1.savefig(out_dir / "step3_sensitivity.pdf", dpi=300)

    # =========================================================================
    # Figure 2: 1D Radial Profiles of the 3 Fitted Model 1 Scenarios
    # =========================================================================
    fig2, axes2 = plt.subplots(1, 4, figsize=(13.5, 4.4), sharey=True)

    styles = [
        ("M1-Min (Fe#≈0.22)",  "--", "tab:green"),
        ("M1-Mean (Fe#≈0.20)", "-",  "black"),
        ("M1-Max (Fe#≈0.18)",  "-.", "tab:orange"),
    ]

    for lbl, ls, col in styles:
        res = models[lbl]
        short_lbl = f"{lbl.split(' ')[0]} ($r_c$={res['r_c']/1e3:.0f} km)"
        axes2[0].plot(res["rho"], r / 1e3, ls=ls, color=col, lw=1.9, label=short_lbl)
        axes2[1].plot(res["M"] / 1e23, r / 1e3, ls=ls, color=col, lw=1.9)
        axes2[2].plot(res["g"], r / 1e3, ls=ls, color=col, lw=1.9)
        axes2[3].plot(res["P"] / 1e9, r / 1e3, ls=ls, color=col, lw=1.9)

    axes2[0].set_xlabel(r"Density $\rho$ (kg/m$^3$)")
    axes2[0].set_ylabel("Radius $r$ (km)")
    axes2[0].legend(loc="lower right", fontsize=8.5)

    axes2[1].set_xlabel(r"Enclosed Mass $M$ ($10^{23}$ kg)")
    axes2[2].set_xlabel(r"Gravity $g$ (m/s$^2$)")
    axes2[3].set_xlabel(r"Pressure $P$ (GPa)")

    for ax in axes2:
        ax.grid(True, alpha=0.35)
        ax.set_ylim(0, R_MARS / 1e3)

  #  fig2.suptitle("Model 1: 4-Layer Homogeneous Mars Profiles (Min / Mean / Max Fitting Models)", fontsize=12)
    fig2.tight_layout()
    fig2.savefig(out_dir / "step3_model1_profiles.pdf", dpi=300)

    print(f"\nSaved plots and data to: {out_dir}")
    plt.show()


if __name__ == "__main__":
    main()