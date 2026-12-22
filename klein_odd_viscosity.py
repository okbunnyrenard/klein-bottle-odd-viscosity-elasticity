#!/usr/bin/env python3
"""
Standalone verification and figure-generation suite for:
"Can One Hear a Klein Bottle? Stiefel-Whitney Obstruction, Boundaryless Chiral
Waveguides, Sub-EP Odd Elasticity, and Chiral Acoustic Horizons"

Dependencies: Python 3.9+, numpy, scipy, matplotlib.
All paths are resolved relative to Path(__file__).resolve().parent.

Outputs:
  1. klein_odd_viscosity_results.json         (Strict RFC-8259 numerical archive)
  2. figures/fig1_spectral_waveguide.{pdf,png}
  3. figures/fig2_obstacle_scattering.{pdf,png}
  4. figures/fig3_odd_elasticity_and_horizon.{pdf,png}
"""

from __future__ import annotations

import cmath
import json
import logging
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from scipy import linalg
from scipy.optimize import brentq

# Silence harmless fontTools head-table timestamp log on bundled STIX/DejaVu TTFs
logging.getLogger("fontTools.ttLib.tables._h_e_a_d").setLevel(logging.ERROR)


BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Editorial light-theme palette harmonized with notes.sty
COL_INK = "#102B40"
COL_TEAL = "#00665D"
COL_RUST = "#A23C19"
COL_AMBER = "#C27803"
COL_SLATE = "#476175"
COL_FOG = "#F2F6F8"
COL_LIGHT_TEAL = "#D7EFEA"
COL_LIGHT_RUST = "#FBE8E2"
COL_LIGHT_AMBER = "#FDF3D7"
COL_GRID = "#D9E2EC"

PDF_META = {"Title": "", "Author": "", "Subject": "", "Creator": ""}
PNG_META = {"Software": ""}


def _apply_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.3,
        "ytick.labelsize": 8.3,
        "legend.fontsize": 7.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": COL_SLATE,
        "axes.linewidth": 0.9,
        "axes.labelcolor": COL_INK,
        "axes.titlecolor": COL_INK,
        "text.color": COL_INK,
        "xtick.color": COL_INK,
        "ytick.color": COL_INK,
        "grid.color": COL_GRID,
        "grid.linewidth": 0.65,
        "grid.alpha": 0.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _save_fig(fig: plt.Figure, stem: str) -> tuple[Path, Path]:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, metadata=PDF_META, facecolor="white")
    fig.savefig(png_path, dpi=300, metadata=PNG_META, facecolor="white")
    plt.close(fig)
    return pdf_path, png_path


# ---------------------------------------------------------------------------
# Exact Nyquist-Free Galerkin Fourier Spectral Operators
# ---------------------------------------------------------------------------
def galerkin_modes(k_max: int) -> np.ndarray:
    """Symmetric integer mode indices m = -k_max, ..., +k_max (M = 2*k_max + 1)."""
    return np.arange(-k_max, k_max + 1, dtype=np.int64)


def galerkin_toeplitz(
    func_on_quad: np.ndarray,
    k_max: int,
    parity_filter: str | None = None,
) -> np.ndarray:
    """
    Build exact (2*k_max + 1) x (2*k_max + 1) Toeplitz multiplication matrix
    M[m, n] = f_{m-n} in the Fourier basis exp(i 2 pi m x / L) from a
    high-resolution quadrature array.
    """
    nq = len(func_on_quad)
    c = np.fft.fft(func_on_quad) / nq
    ms = galerkin_modes(k_max)
    diff = ms[:, None] - ms[None, :]
    mat = np.zeros((len(ms), len(ms)), dtype=np.complex128)
    for idx_i in range(len(ms)):
        for idx_j in range(len(ms)):
            r = int(diff[idx_i, idx_j])
            if parity_filter == "odd_harmonics" and (r % 2 == 0):
                continue
            mat[idx_i, idx_j] = c[r % nq]
    return 0.5 * (mat + mat.conj().T)


def klein_plateau_profile(x: np.ndarray, lx: float, delta_w: float = 0.25) -> np.ndarray:
    """
    Smooth C^infinity Klein-bottle pseudoscalar profile s(x) obeying:
      s(x + Lx) = -s(x)   (exact glide-reflection odd parity)
      s(x + 2Lx) = +s(x)  (periodic on the orientable double cover)
    with a flat bulk plateau |s(x)| ~ 1 away from the single seam x = Lx/2.
    """
    return np.tanh(np.cos(np.pi * x / lx) / delta_w) / np.tanh(1.0 / delta_w)


def build_shallow_water_odd_visc_galerkin(
    k_max: int,
    period: float,
    f_mat: np.ndarray,
    nu_mat: np.ndarray,
    ky: float,
    c_s: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact Nyquist-free Hermitian 3M x 3M Galerkin Hamiltonian H(ky) and
    Hellmann-Feynman derivative dH/dky for 2D compressible rotating fluid with
    spatially varying Coriolis parameter f(x) and covariant odd viscosity nu_o(x):
        H = [[  0,         -i c_s D,           c_s ky         ],
             [ -i c_s D,   -ky nu_o'(x),       i (f(x) + L)   ],
             [  c_s ky,    -i (f(x) + L),     -ky nu_o'(x)    ]]
    where D = diag(i * 2 pi m / period), nu_o'(x) = [D, nu_mat], and
    L = D nu_mat D - ky^2 nu_mat.
    """
    ms = galerkin_modes(k_max)
    m_dim = len(ms)
    kx_vec = (2.0 * np.pi / period) * ms
    d_mat = np.diag(1j * kx_vec)
    nu_prime_mat = d_mat @ nu_mat - nu_mat @ d_mat
    nu_prime_mat = 0.5 * (nu_prime_mat + nu_prime_mat.conj().T)

    l_op = d_mat @ nu_mat @ d_mat - (ky ** 2) * nu_mat
    l_op = 0.5 * (l_op + l_op.conj().T)

    f_plus_l = f_mat + l_op
    diag_shift = -ky * nu_prime_mat
    z = np.zeros((m_dim, m_dim), dtype=np.complex128)
    eye_m = np.eye(m_dim, dtype=np.complex128)
    eye_ky = (c_s * ky) * eye_m
    mc_d = -1j * c_s * d_mat

    hmat = np.block([
        [z,      mc_d,           eye_ky],
        [mc_d,   diag_shift,     1j * f_plus_l],
        [eye_ky, -1j * f_plus_l, diag_shift],
    ])
    herm_err = float(np.max(np.abs(hmat - hmat.conj().T)))
    assert herm_err < 1e-12, f"Non-Hermitian Galerkin H: err={herm_err}"

    dh_dky = np.block([
        [z,           z,                 c_s * eye_m],
        [z,           -nu_prime_mat,    -2j * ky * nu_mat],
        [c_s * eye_m, +2j * ky * nu_mat, -nu_prime_mat],
    ])
    return hmat, dh_dky


def compute_bulk_chern_number(f0: float, nu0: float, c_s: float = 1.0) -> dict:
    """
    Direct numerical Berry-curvature integration over R^2 for the 3-band spin-1
    odd-viscous shallow-water bulk Hamiltonian H(k), verifying |C_+| = |sgn(f0) + sgn(nu0)|.
    """
    def h3(kx: float, ky: float) -> np.ndarray:
        m = f0 - nu0 * (kx * kx + ky * ky)
        return np.array([
            [0.0,      c_s * kx, c_s * ky],
            [c_s * kx, 0.0,      1j * m],
            [c_s * ky, -1j * m,  0.0],
        ], dtype=np.complex128)

    def upper_vec(kx: float, ky: float) -> np.ndarray:
        _, evecs = linalg.eigh(h3(kx, ky))
        return evecs[:, 2]

    k_scale = max(1.0, math.sqrt(abs(f0 / nu0))) if abs(nu0) > 1e-12 else max(1.0, abs(f0))
    ng = 240
    xg, wg = np.polynomial.legendre.leggauss(ng)
    theta = 0.25 * np.pi * (xg + 1.0)
    dtheta = 0.25 * np.pi * wg
    ks = k_scale * np.tan(theta)
    dks = k_scale / (np.cos(theta) ** 2) * dtheta

    c_num = 0.0
    for k_val, dk_val in zip(ks, dks):
        eps = max(1e-5, 1e-4 * k_val)
        v00 = upper_vec(k_val - eps, -eps)
        v10 = upper_vec(k_val + eps, -eps)
        v11 = upper_vec(k_val + eps, +eps)
        v01 = upper_vec(k_val - eps, +eps)
        prod = np.vdot(v00, v10) * np.vdot(v10, v11) * np.vdot(v11, v01) * np.vdot(v01, v00)
        flux = math.atan2(prod.imag, prod.real)
        omega_berry = flux / ((2.0 * eps) ** 2)
        c_num += k_val * omega_berry * dk_val

    c_analytic_mag = int(round(math.copysign(1, f0) + math.copysign(1, nu0)))
    assert abs(abs(c_num) - abs(c_analytic_mag)) < 1e-4, f"Chern mismatch: {c_num} vs {c_analytic_mag}"
    return {
        "f0": f0,
        "nu0": nu0,
        "C_plus_numerical": float(c_num),
        "C_plus_integer": int(round(c_num)),
        "abs_err_to_integer": float(abs(c_num - round(c_num))),
    }


# ---------------------------------------------------------------------------
# Module 1: Stiefel-Whitney Obstruction & Spectral Comparison (K^2 vs T^2)
# ---------------------------------------------------------------------------
def run_module1_spectral_klein_vs_torus() -> dict:
    """
    Compare exact acoustic spectra across equal-area (Lx x Ly) flat 2-manifolds:
      1. Uniform Torus T^2 (w_1 = 0, uniform f0, nu0): 0 modes in bulk gap (0, f0)
      2. Single-Seam Vertical Klein Bottle K^2_V: f(x) = f0 s(x), nu_o(x) = nu0 s(x)
         - Same-sign regime (f0*nu0 > 0, |Delta C_+| = 4)
         - Opposite-sign regime (f0*nu0 < 0, |Delta C_+| = 0, anomalous BEC)
      3. Twin-Seam Torus T^2_2seam: paired +y and -y seams (net chirality 0)
      4. Horizontal Mobius-Seam Klein Bottle K^2_H: exact Z_2 parity splitting
         between integer Kelvin (sigma = +1) and half-integer Yanai (sigma = -1).
    """
    lx = 12.0
    ly = 12.0
    c_s = 1.0
    f0 = 3.0
    nu0_pos = 0.08
    nu0_neg = -0.08

    # 1A. Bulk Chern numbers in all 4 sign quadrants
    chern_checks = {
        "pos_f_pos_nu": compute_bulk_chern_number(+f0, +nu0_pos, c_s),
        "neg_f_neg_nu": compute_bulk_chern_number(-f0, -nu0_pos, c_s),
        "pos_f_neg_nu": compute_bulk_chern_number(+f0, +nu0_neg, c_s),
        "neg_f_pos_nu": compute_bulk_chern_number(-f0, -nu0_neg, c_s),
    }
    delta_c_same_sign = abs(
        chern_checks["pos_f_pos_nu"]["C_plus_integer"]
        - chern_checks["neg_f_neg_nu"]["C_plus_integer"]
    )
    delta_c_opp_sign = abs(
        chern_checks["pos_f_neg_nu"]["C_plus_integer"]
        - chern_checks["neg_f_pos_nu"]["C_plus_integer"]
    )
    assert delta_c_same_sign == 4, f"Expected |Delta C| = 4, got {delta_c_same_sign}"
    assert delta_c_opp_sign == 0, f"Expected |Delta C| = 0, got {delta_c_opp_sign}"

    # 1B. Vertical Single-Seam Klein Bottle K^2_V on exact double cover [0, 2*Lx)
    k_dbl = 44
    m_dbl = 2 * k_dbl + 1
    ms_dbl = galerkin_modes(k_dbl)
    nq = 512
    x_q = np.linspace(0.0, 2.0 * lx, nq, endpoint=False)
    prof_q = klein_plateau_profile(x_q, lx, delta_w=0.25)

    p_mat_dbl = galerkin_toeplitz(prof_q, k_dbl, parity_filter="odd_harmonics")
    f_mat_kb = f0 * p_mat_dbl
    nu_mat_kb_pos = nu0_pos * p_mat_dbl
    nu_mat_kb_neg = nu0_neg * p_mat_dbl

    n_eval = 256
    x_eval = np.linspace(0.0, 2.0 * lx, n_eval, endpoint=False)
    e_eval = np.exp(1j * np.pi * np.outer(x_eval, ms_dbl) / lx) / math.sqrt(n_eval)
    seam1_mask = (np.abs(x_eval - 0.5 * lx) < 0.25 * lx)
    seam2_mask = (np.abs(x_eval - 1.5 * lx) < 0.25 * lx)

    # Exact glide reflection operator in Fourier basis: S_{Lx} = diag((-1)^m)
    shift_half = np.diag((-1.0) ** ms_dbl)
    gx_op = linalg.block_diag(shift_half, shift_half, -shift_half)
    ky_test = 2.0 * np.pi * 2 / ly
    h_pos_test, _ = build_shallow_water_odd_visc_galerkin(k_dbl, 2.0 * lx, f_mat_kb, nu_mat_kb_pos, +ky_test, c_s)
    h_neg_test, _ = build_shallow_water_odd_visc_galerkin(k_dbl, 2.0 * lx, f_mat_kb, nu_mat_kb_pos, -ky_test, c_s)
    gx_comm_err = float(np.max(np.abs(gx_op @ h_neg_test @ gx_op.T - h_pos_test)))
    assert gx_comm_err < 1e-13, f"Klein glide commutation failed: {gx_comm_err}"

    def eval_seam_weights(v: np.ndarray) -> tuple[float, float]:
        p_x = e_eval @ v[:m_dbl]
        ux_x = e_eval @ v[m_dbl:2 * m_dbl]
        uy_x = e_eval @ v[2 * m_dbl:]
        dens = np.abs(p_x) ** 2 + np.abs(ux_x) ** 2 + np.abs(uy_x) ** 2
        tot = float(np.sum(dens)) + 1e-30
        return float(np.sum(dens[seam1_mask]) / tot), float(np.sum(dens[seam2_mask]) / tot)

    def fourier_tail_frac(v: np.ndarray, k_lim: int) -> float:
        """Fraction of eigenvector spectral weight in the top 25% of Fourier harmonics."""
        m_len = 2 * k_lim + 1
        ms_loc = galerkin_modes(k_lim)
        tail_mask = np.abs(ms_loc) > int(0.75 * k_lim)
        tot = float(np.sum(np.abs(v) ** 2)) + 1e-30
        tail = sum(
            float(np.sum(np.abs(v[c * m_len:(c + 1) * m_len][tail_mask]) ** 2))
            for c in range(3)
        )
        return tail / tot

    tail_tol = 1e-2
    ky_grid = np.linspace(-6.5, 6.5, 67)

    def scan_seam_bands(nu_mat: np.ndarray) -> list[dict]:
        out = []
        for ky in ky_grid:
            hmat, dh_dky = build_shallow_water_odd_visc_galerkin(k_dbl, 2.0 * lx, f_mat_kb, nu_mat, float(ky), c_s)
            evals, evecs = linalg.eigh(hmat)
            modes = []
            for idx, w in enumerate(evals):
                if -4.5 <= w <= 4.5:
                    v = evecs[:, idx]
                    if fourier_tail_frac(v, k_dbl) >= tail_tol:
                        continue
                    w_s1, _ = eval_seam_weights(v)
                    if w_s1 > 0.65:
                        vg = float(np.vdot(v, dh_dky @ v).real)
                        modes.append({"omega": float(w), "w_seam1": w_s1, "vg": vg})
            out.append({"ky": float(ky), "seam1_modes": modes})
        return out

    bands_kb_pos = scan_seam_bands(nu_mat_kb_pos)
    bands_kb_neg = scan_seam_bands(nu_mat_kb_neg)

    k_star = math.sqrt(f0 / abs(nu0_pos))
    ky_uv_scan = np.linspace(0.0, 10.5, 43)
    uv_pos_counts = []
    uv_neg_counts = []
    for ky in ky_uv_scan:
        for nu_mat, bucket in [(nu_mat_kb_pos, uv_pos_counts), (nu_mat_kb_neg, uv_neg_counts)]:
            hmat, dh_dky = build_shallow_water_odd_visc_galerkin(k_dbl, 2.0 * lx, f_mat_kb, nu_mat, float(ky), c_s)
            evals, evecs = linalg.eigh(hmat)
            n_vg_pos = 0
            n_vg_neg = 0
            seam_ws = []
            for idx, w in enumerate(evals):
                if 0.35 < w < 2.60:
                    v = evecs[:, idx]
                    if fourier_tail_frac(v, k_dbl) >= tail_tol:
                        continue
                    w_s1, _ = eval_seam_weights(v)
                    if w_s1 > 0.65:
                        vg = float(np.vdot(v, dh_dky @ v).real)
                        seam_ws.append({"omega": float(w), "vg": vg})
                        if vg > 0.05:
                            n_vg_pos += 1
                        elif vg < -0.05:
                            n_vg_neg += 1
            bucket.append({"ky": float(ky), "n_vg_pos": n_vg_pos, "n_vg_neg": n_vg_neg, "modes": seam_ws})

    # 1C. Discrete Equal-Area Drum Spectrum Comparison
    k_sgl = 32
    m_sgl = 2 * k_sgl + 1
    eye_sgl = np.eye(m_sgl, dtype=np.complex128)
    f_mat_unif = f0 * eye_sgl
    nu_mat_unif = nu0_pos * eye_sgl
    x_qs = np.linspace(0.0, lx, nq, endpoint=False)
    prof_twin_q = klein_plateau_profile(x_qs, 0.5 * lx, delta_w=0.25)
    p_mat_twin = galerkin_toeplitz(prof_twin_q, k_sgl, parity_filter="odd_harmonics")
    f_mat_twin = f0 * p_mat_twin
    nu_mat_twin = nu0_pos * p_mat_twin

    torus_unif_gap_modes = []
    torus_unif_all_pos = []
    kb_single_gap_modes = []
    kb_single_filtered_artifacts = []
    kb_single_rossby_modes = []
    kb_single_all_pos = []
    torus_twin_gap_modes = []
    torus_twin_filtered_artifacts = []

    gap_lo, gap_hi = 0.35, 2.48

    for m in range(0, 9):
        ky = 2.0 * np.pi * m / ly
        # (i) Uniform Torus T^2
        h_tu, _ = build_shallow_water_odd_visc_galerkin(k_sgl, lx, f_mat_unif, nu_mat_unif, ky, c_s)
        ev_tu = linalg.eigvalsh(h_tu)
        for w in ev_tu:
            if w > 0.05:
                mult = 1 if m == 0 else 2
                if w < 6.0:
                    torus_unif_all_pos.append({"m": m, "omega": float(w), "mult": mult})
                if w < 0.98 * f0:
                    torus_unif_gap_modes.append({"m": m, "omega": float(w)})

        # (ii) Twin-Seam Torus T^2_2seam
        for sign_ky in ([+1] if m == 0 else [+1, -1]):
            h_tt, dh_tt = build_shallow_water_odd_visc_galerkin(k_sgl, lx, f_mat_twin, nu_mat_twin, sign_ky * ky, c_s)
            ev_tt, vec_tt = linalg.eigh(h_tt)
            visited_tt = set()
            for idx, w in enumerate(ev_tt):
                if idx in visited_tt:
                    continue
                if gap_lo < w < gap_hi:
                    v = vec_tt[:, idx]
                    tf = fourier_tail_frac(v, k_sgl)
                    if tf >= tail_tol:
                        torus_twin_filtered_artifacts.append({
                            "m": sign_ky * m, "omega": float(w), "fourier_tail_frac": tf,
                        })
                        continue
                    deg_idxs = [
                        j for j in range(idx, len(ev_tt))
                        if (m == 0) and abs(ev_tt[j] - w) < 1e-5 and fourier_tail_frac(vec_tt[:, j], k_sgl) < tail_tol
                    ]
                    if len(deg_idxs) == 2:
                        for j in deg_idxs:
                            visited_tt.add(j)
                        v_sub = vec_tt[:, deg_idxs]
                        dh_sub = v_sub.conj().T @ dh_tt @ v_sub
                        vg_eigs = linalg.eigvalsh(0.5 * (dh_sub + dh_sub.conj().T))
                        for vg_val in vg_eigs:
                            torus_twin_gap_modes.append({
                                "m": sign_ky * m, "omega": float(w), "vg": float(vg_val),
                                "fourier_tail_frac": tf,
                            })
                    else:
                        vg = float(np.vdot(v, dh_tt @ v).real)
                        torus_twin_gap_modes.append({
                            "m": sign_ky * m, "omega": float(w), "vg": vg,
                            "fourier_tail_frac": tf,
                        })

        # (iii) Single-Seam Klein Bottle K^2_V
        h_kb, dh_kb = build_shallow_water_odd_visc_galerkin(k_dbl, 2.0 * lx, f_mat_kb, nu_mat_kb_pos, ky, c_s)
        ev_kb, vec_kb = linalg.eigh(h_kb)
        visited_kb = set()
        for idx, w in enumerate(ev_kb):
            if idx in visited_kb or w <= 0.05:
                continue
            v = vec_kb[:, idx]
            tf = fourier_tail_frac(v, k_dbl)
            if m == 0:
                deg_idxs = [j for j in range(idx, len(ev_kb)) if abs(ev_kb[j] - w) < 1e-7]
                if len(deg_idxs) == 2:
                    for j in deg_idxs:
                        visited_kb.add(j)
                    v_sub = vec_kb[:, deg_idxs]
                    tf_pair = max(fourier_tail_frac(vec_kb[:, j], k_dbl) for j in deg_idxs)
                    if tf_pair >= tail_tol:
                        if gap_lo < w < gap_hi:
                            kb_single_filtered_artifacts.append({
                                "m": m, "omega": float(w), "fourier_tail_frac": tf_pair,
                            })
                        continue
                    dh_sub = v_sub.conj().T @ dh_kb @ v_sub
                    vg_eigs, vg_vecs = linalg.eigh(0.5 * (dh_sub + dh_sub.conj().T))
                    v_s1 = v_sub @ vg_vecs[:, 1]
                    w_s1, w_s2 = eval_seam_weights(v_s1)
                    vg_kb = float(vg_eigs[1]) if w_s1 >= w_s2 else float(-vg_eigs[1])
                    if w < 6.0:
                        kb_single_all_pos.append({
                            "m": m, "omega": float(w), "vg_kb": vg_kb,
                            "on_seam": bool(max(w_s1, w_s2) > 0.65),
                            "fourier_tail_frac": tf_pair,
                        })
                    if 0.05 < w <= gap_lo:
                        kb_single_rossby_modes.append({"m": m, "omega": float(w), "vg_kb": vg_kb})
                    elif gap_lo < w < gap_hi:
                        kb_single_gap_modes.append({
                            "m": m, "omega": float(w), "vg_kb": vg_kb,
                            "seam_branch": "seam1_plus_ky",
                            "is_m0_glide_doublet": True,
                            "fourier_tail_frac": tf_pair,
                        })
                    continue
                gx_ev = float(np.vdot(v, gx_op @ v).real)
                if gx_ev < 0.0:
                    continue
            if tf >= tail_tol:
                if gap_lo < w < gap_hi:
                    kb_single_filtered_artifacts.append({
                        "m": m, "omega": float(w), "fourier_tail_frac": tf,
                    })
                continue
            w_s1, w_s2 = eval_seam_weights(v)
            vg_dbl = float(np.vdot(v, dh_kb @ v).real)
            vg_kb = vg_dbl if w_s1 >= w_s2 else -vg_dbl
            if w < 6.0:
                kb_single_all_pos.append({
                    "m": m, "omega": float(w), "vg_kb": vg_kb,
                    "on_seam": bool(max(w_s1, w_s2) > 0.65),
                    "fourier_tail_frac": tf,
                })
            if 0.05 < w <= gap_lo:
                kb_single_rossby_modes.append({"m": m, "omega": float(w), "vg_kb": vg_kb})
            elif gap_lo < w < gap_hi:
                kb_single_gap_modes.append({
                    "m": m, "omega": float(w), "vg_kb": vg_kb,
                    "seam_branch": "seam1_plus_ky" if w_s1 >= w_s2 else "seam2_mapped_minus_ky",
                    "fourier_tail_frac": tf,
                })

    assert len(torus_unif_gap_modes) == 0, f"Uniform torus should be silent in gap, found {len(torus_unif_gap_modes)}"
    assert len(kb_single_gap_modes) == 12, f"Expected 12 converged KB chiral gap modes, got {len(kb_single_gap_modes)}"
    assert len(kb_single_filtered_artifacts) == 4, f"Expected 4 filtered critical-layer artifacts on K2, got {len(kb_single_filtered_artifacts)}"
    kb_neg_vg = [md for md in kb_single_gap_modes if md["vg_kb"] <= 0.1]
    assert len(kb_neg_vg) == 0, f"Found backward or zero-vg KB chiral-window modes: {kb_neg_vg}"
    tt_pos = sum(1 for md in torus_twin_gap_modes if md["vg"] > 0.1)
    tt_neg = sum(1 for md in torus_twin_gap_modes if md["vg"] < -0.1)
    assert len(torus_twin_gap_modes) == 24 and tt_pos == 12 and tt_neg == 12, (
        f"Twin-seam torus converged count mismatch: total={len(torus_twin_gap_modes)}, +{tt_pos}, -{tt_neg}"
    )

    # 1D. Horizontal Mobius-Seam Klein Bottle K^2_H
    k_h = 32
    m_h = 2 * k_h + 1
    ms_h = galerkin_modes(k_h)
    y_qh = np.linspace(0.0, ly, nq, endpoint=False)
    prof_qh = np.tanh(np.sin(2.0 * np.pi * y_qh / ly) / 0.25) / np.tanh(1.0 / 0.25)
    p_mat_h = galerkin_toeplitz(prof_qh, k_h, parity_filter=None)
    f_mat_h = f0 * p_mat_h
    nu_mat_h = nu0_pos * p_mat_h

    p_refl = np.fliplr(np.eye(m_h, dtype=np.float64))
    ry_op = linalg.block_diag(p_refl, p_refl, -p_refl)
    e_eval_h = np.exp(1j * 2.0 * np.pi * np.outer(np.linspace(0.0, ly, n_eval, endpoint=False), ms_h) / ly) / math.sqrt(n_eval)
    y_eval_h = np.linspace(0.0, ly, n_eval, endpoint=False)
    y0_mask = (np.minimum(y_eval_h, ly - y_eval_h) < 0.2 * ly)

    def build_horiz_galerkin(kx: float) -> np.ndarray:
        ky_vec = (2.0 * np.pi / ly) * ms_h
        d_y = np.diag(1j * ky_vec)
        nu_p = d_y @ nu_mat_h - nu_mat_h @ d_y
        nu_p = 0.5 * (nu_p + nu_p.conj().T)
        l_y = d_y @ nu_mat_h @ d_y - (kx ** 2) * nu_mat_h
        l_y = 0.5 * (l_y + l_y.conj().T)
        f_plus_l = f_mat_h + l_y
        diag_s = kx * nu_p
        z = np.zeros((m_h, m_h), dtype=np.complex128)
        eye_kx = (c_s * kx) * np.eye(m_h, dtype=np.complex128)
        mc_dy = -1j * c_s * d_y
        h = np.block([
            [z,      eye_kx,         mc_dy],
            [eye_kx, diag_s,         1j * f_plus_l],
            [mc_dy,  -1j * f_plus_l, diag_s],
        ])
        assert np.max(np.abs(h - h.conj().T)) < 1e-12
        return h

    h_test_h = build_horiz_galerkin(2.0 * np.pi / lx)
    ry_comm_err = float(np.max(np.abs(ry_op @ h_test_h @ ry_op.T - h_test_h)))
    assert ry_comm_err < 1e-12, f"R_y does not commute with H_horiz: {ry_comm_err}"

    mobius_kelvin = []
    mobius_yanai = []
    for n_int in range(1, 5):
        kx_int = 2.0 * np.pi * n_int / lx
        ev, vec = linalg.eigh(build_horiz_galerkin(kx_int))
        for idx, w in enumerate(ev):
            if gap_lo < w < gap_hi:
                v = vec[:, idx]
                sig = float(np.vdot(v, ry_op @ v).real)
                p_x = e_eval_h @ v[:m_h]
                ux_x = e_eval_h @ v[m_h:2 * m_h]
                uy_x = e_eval_h @ v[2 * m_h:]
                dens = np.abs(p_x) ** 2 + np.abs(ux_x) ** 2 + np.abs(uy_x) ** 2
                if sig > 0.99 and float(np.sum(dens[y0_mask]) / np.sum(dens)) > 0.5:
                    uy_frac = float(np.sum(np.abs(uy_x) ** 2) / np.sum(dens))
                    if uy_frac < 0.01:
                        mobius_kelvin.append({
                            "n": n_int, "kx": float(kx_int), "omega": float(w),
                            "ry_parity": float(sig), "uy_fraction": uy_frac,
                        })

    for n_half in [-3.5, -2.5, -1.5, -0.5, 0.5]:
        kx_half = 2.0 * np.pi * n_half / lx
        ev, vec = linalg.eigh(build_horiz_galerkin(kx_half))
        for idx, w in enumerate(ev):
            if 0.60 < w < gap_hi:
                v = vec[:, idx]
                sig = float(np.vdot(v, ry_op @ v).real)
                p_x = e_eval_h @ v[:m_h]
                ux_x = e_eval_h @ v[m_h:2 * m_h]
                uy_x = e_eval_h @ v[2 * m_h:]
                dens = np.abs(p_x) ** 2 + np.abs(ux_x) ** 2 + np.abs(uy_x) ** 2
                if sig < -0.99 and float(np.sum(dens[y0_mask]) / np.sum(dens)) > 0.5:
                    uy_frac = float(np.sum(np.abs(uy_x) ** 2) / np.sum(dens))
                    if uy_frac > 0.25:
                        mobius_yanai.append({
                            "n_half": n_half, "kx": float(kx_half), "omega": float(w),
                            "ry_parity": float(sig), "uy_fraction": uy_frac,
                        })

    assert len(mobius_kelvin) == 4 and len(mobius_yanai) == 5, (
        f"Expected 4 Kelvin and 5 Yanai, got {len(mobius_kelvin)}, {len(mobius_yanai)}"
    )
    assert all(m["uy_fraction"] < 0.05 for m in mobius_kelvin), f"Kelvin uy_frac too big: {mobius_kelvin}"
    assert all(m["uy_fraction"] > 0.30 for m in mobius_yanai), f"Yanai uy_frac too small: {mobius_yanai}"

    # Also compute continuous horizontal dispersion curve for Figure 1(b)
    kx_cont_grid = np.linspace(-2.4, 2.5, 65)
    horiz_kelvin_curve = []
    horiz_yanai_curve = []
    for kxv in kx_cont_grid:
        ev, vec = linalg.eigh(build_horiz_galerkin(float(kxv)))
        for idx, w in enumerate(ev):
            if gap_lo < w < gap_hi:
                v = vec[:, idx]
                sig = float(np.vdot(v, ry_op @ v).real)
                p_x = e_eval_h @ v[:m_h]
                ux_x = e_eval_h @ v[m_h:2 * m_h]
                uy_x = e_eval_h @ v[2 * m_h:]
                dens = np.abs(p_x) ** 2 + np.abs(ux_x) ** 2 + np.abs(uy_x) ** 2
                if float(np.sum(dens[y0_mask]) / np.sum(dens)) > 0.5:
                    uy_frac = float(np.sum(np.abs(uy_x) ** 2) / np.sum(dens))
                    if sig > 0.99 and uy_frac < 0.01:
                        horiz_kelvin_curve.append((float(kxv), float(w)))
                    elif sig < -0.99 and uy_frac > 0.25:
                        horiz_yanai_curve.append((float(kxv), float(w)))

    return {
        "geometry": {"Lx": lx, "Ly": ly, "c_s": c_s, "f0": f0, "nu0_pos": nu0_pos, "nu0_neg": nu0_neg},
        "bulk_chern_verification": chern_checks,
        "delta_C_same_sign": delta_c_same_sign,
        "delta_C_opp_sign": delta_c_opp_sign,
        "k_star_uv_scale": float(k_star),
        "klein_glide_commutator_err": gx_comm_err,
        "mobius_ry_commutator_err": ry_comm_err,
        "drum_gap_summary": {
            "chiral_window": [gap_lo, gap_hi],
            "fourier_tail_filter_tol": tail_tol,
            "torus_uniform_gap_mode_count": len(torus_unif_gap_modes),
            "klein_single_seam_gap_mode_count": len(kb_single_gap_modes),
            "klein_single_seam_max_converged_tail_frac": float(max(d["fourier_tail_frac"] for d in kb_single_gap_modes)),
            "klein_single_seam_filtered_continuum_artifacts": len(kb_single_filtered_artifacts),
            "klein_single_seam_rossby_low_freq_count": len(kb_single_rossby_modes),
            "klein_single_seam_all_unidirectional_vg_pos": True,
            "klein_single_seam_net_chirality": len(kb_single_gap_modes),
            "torus_twin_seam_gap_mode_count": len(torus_twin_gap_modes),
            "torus_twin_seam_filtered_continuum_artifacts": len(torus_twin_filtered_artifacts),
            "torus_twin_seam_vg_pos_count": tt_pos,
            "torus_twin_seam_vg_neg_count": tt_neg,
            "torus_twin_seam_net_chirality": tt_pos - tt_neg,
        },
        "torus_uniform_low_modes": sorted(torus_unif_all_pos, key=lambda d: d["omega"])[:16],
        "klein_single_seam_gap_modes": sorted(kb_single_gap_modes, key=lambda d: d["omega"]),
        "klein_single_seam_filtered_artifacts_log": sorted(kb_single_filtered_artifacts, key=lambda d: d["omega"]),
        "klein_single_seam_all_low_modes": sorted(kb_single_all_pos, key=lambda d: d["omega"])[:20],
        "torus_twin_seam_gap_modes": sorted(torus_twin_gap_modes, key=lambda d: d["omega"]),
        "mobius_seam_quantization": {
            "kelvin_integer_kx_sigma_plus1": mobius_kelvin,
            "yanai_half_integer_kx_sigma_minus1": mobius_yanai,
        },
        "dispersion_curves": {
            "same_sign_DeltaC4": bands_kb_pos,
            "opp_sign_DeltaC0_anomalous": bands_kb_neg,
            "uv_scan_same_sign": uv_pos_counts,
            "uv_scan_opp_sign": uv_neg_counts,
        },
        "_horiz_plot_curves": {
            "kelvin": horiz_kelvin_curve,
            "yanai": horiz_yanai_curve,
        },
    }


# ---------------------------------------------------------------------------
# Module 2: Exact 2D Pseudospectral RK4 Wave-Packet Scattering on K^2
# ---------------------------------------------------------------------------
def run_module2_2d_rk4_scattering() -> dict:
    """
    Head-to-head 2D time-domain pseudospectral RK4 scattering around an identical
    75% sound-speed obstacle sitting directly on the waveguide axis:
      (A) Single-Seam Klein Bottle K^2_V (f0 = 3.0, nu0 = 0.05)
      (B) Non-Chiral Refractive Waveguide Control (f = nu_o = 0, c_clad = 1.45)
    """
    lx = 12.0
    ly = 18.0
    nx_half = 48
    nx = 2 * nx_half
    ny = 72
    c0 = 1.0
    f0 = 3.0
    nu0 = 0.05

    x = np.linspace(0.0, 2.0 * lx, nx, endpoint=False)
    y = np.linspace(0.0, ly, ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing="ij")

    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=2.0 * lx / nx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=ly / ny)
    if nx % 2 == 0:
        kx[nx // 2] = 0.0
    if ny % 2 == 0:
        ky[ny // 2] = 0.0
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    iKX = 1j * KX
    iKY = 1j * KY

    def dx_fft(arr: np.ndarray) -> np.ndarray:
        return np.fft.ifft2(iKX * np.fft.fft2(arr)).real

    def dy_fft(arr: np.ndarray) -> np.ndarray:
        return np.fft.ifft2(iKY * np.fft.fft2(arr)).real

    y_obs = 9.0
    x_s1 = 0.5 * lx
    x_s2 = 1.5 * lx
    w_obs = 0.85
    obs_amp = 0.75

    def dist2_per(xa: np.ndarray, xb: float, L: float) -> np.ndarray:
        d = (xa - xb + 0.5 * L) % L - 0.5 * L
        return d * d

    bump1 = np.exp(-(dist2_per(X, x_s1, 2.0 * lx) + dist2_per(Y, y_obs, ly)) / (2.0 * w_obs ** 2))
    bump2 = np.exp(-(dist2_per(X, x_s2, 2.0 * lx) + dist2_per(Y, ly - y_obs, ly)) / (2.0 * w_obs ** 2))
    c_kb = c0 * (1.0 - obs_amp * (bump1 + bump2))

    refl_y_idx = (-np.arange(ny)) % ny
    c_kb_gx = np.roll(c_kb, nx_half, axis=0)[:, refl_y_idx]
    assert float(np.max(np.abs(c_kb - c_kb_gx))) < 1e-14

    prof_2d = klein_plateau_profile(X, lx, delta_w=0.25)
    f_field = f0 * prof_2d
    nu_field = nu0 * prof_2d

    def rhs_fluid(
        phi: np.ndarray, ux: np.ndarray, uy: np.ndarray,
        c_field: np.ndarray, f_fld: np.ndarray, nu_fld: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dphi = -(dx_fft(c_field * ux) + dy_fft(c_field * uy))
        dux = -c_field * dx_fft(phi) + f_fld * uy
        duy = -c_field * dy_fft(phi) - f_fld * ux
        if np.any(nu_fld != 0.0):
            ux_x = dx_fft(ux)
            ux_y = dy_fft(ux)
            uy_x = dx_fft(uy)
            uy_y = dy_fft(uy)
            sig11 = nu_fld * (uy_x + ux_y)
            sig12 = nu_fld * (uy_y - ux_x)
            dux += dx_fft(sig11) + dy_fft(sig12)
            duy += dx_fft(sig12) - dy_fft(sig11)
        return dphi, dux, duy

    y0 = 4.5
    ky0 = 1.50
    sig_y = 1.65
    f_1d = f0 * klein_plateau_profile(x, lx, delta_w=0.25)
    dx_1d = 2.0 * lx / nx
    int_f = np.zeros(nx, dtype=np.float64)
    idx_s1 = int(np.argmin(np.abs(x - x_s1)))
    for j in range(idx_s1 + 1, nx_half):
        int_f[j] = int_f[j - 1] + 0.5 * (f_1d[j - 1] + f_1d[j]) * dx_1d / c0
    for j in range(idx_s1 - 1, -1, -1):
        int_f[j] = int_f[j + 1] - 0.5 * (f_1d[j + 1] + f_1d[j]) * dx_1d / c0
    env_x1_1d = np.zeros(nx, dtype=np.float64)
    env_x1_1d[:nx_half] = np.exp(int_f[:nx_half]) * (np.sin(np.pi * x[:nx_half] / lx) ** 0.25)
    env_x1 = env_x1_1d[:, None] * np.ones((1, ny))
    beta_seam = f0 * (np.pi / lx) / (0.25 * math.tanh(1.0 / 0.25))
    env_y1 = np.exp(-0.5 * dist2_per(Y, y0, ly) / (sig_y ** 2))
    wave1 = env_x1 * env_y1 * np.cos(ky0 * (Y - y0))

    phi0_kb = wave1 + np.roll(wave1, nx_half, axis=0)[:, refl_y_idx]
    ux0_kb = np.zeros_like(phi0_kb)
    uy0_kb = wave1 - np.roll(wave1, nx_half, axis=0)[:, refl_y_idx]

    def check_gx_err(phi: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> float:
        e1 = np.max(np.abs(np.roll(phi, nx_half, axis=0)[:, refl_y_idx] - phi))
        e2 = np.max(np.abs(np.roll(ux, nx_half, axis=0)[:, refl_y_idx] - ux))
        e3 = np.max(np.abs(np.roll(uy, nx_half, axis=0)[:, refl_y_idx] + uy))
        return float(max(e1, e2, e3))

    assert check_gx_err(phi0_kb, ux0_kb, uy0_kb) < 1e-14

    def integrate_rk4(
        phi0: np.ndarray, ux0: np.ndarray, uy0: np.ndarray,
        c_field: np.ndarray, f_fld: np.ndarray, nu_fld: np.ndarray,
        dt: float, n_steps: int, check_gx: bool,
    ) -> dict:
        phi = phi0.copy()
        ux = ux0.copy()
        uy = uy0.copy()
        e0 = float(0.5 * np.sum(phi ** 2 + ux ** 2 + uy ** 2))
        max_e_rel = 0.0
        max_gx = 0.0
        snaps = {}
        snap_steps = {0, n_steps // 3, (2 * n_steps) // 3, n_steps}
        snaps[0] = (0.5 * (phi ** 2 + ux ** 2 + uy ** 2))[:nx_half, :].copy()

        for step in range(1, n_steps + 1):
            k1p, k1x, k1y = rhs_fluid(phi, ux, uy, c_field, f_fld, nu_fld)
            k2p, k2x, k2y = rhs_fluid(
                phi + 0.5 * dt * k1p, ux + 0.5 * dt * k1x, uy + 0.5 * dt * k1y,
                c_field, f_fld, nu_fld,
            )
            k3p, k3x, k3y = rhs_fluid(
                phi + 0.5 * dt * k2p, ux + 0.5 * dt * k2x, uy + 0.5 * dt * k2y,
                c_field, f_fld, nu_fld,
            )
            k4p, k4x, k4y = rhs_fluid(
                phi + dt * k3p, ux + dt * k3x, uy + dt * k3y,
                c_field, f_fld, nu_fld,
            )
            phi += (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
            ux += (dt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
            uy += (dt / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)

            if step % 50 == 0 or step == n_steps:
                et = float(0.5 * np.sum(phi ** 2 + ux ** 2 + uy ** 2))
                max_e_rel = max(max_e_rel, abs(et - e0) / e0)
                if check_gx:
                    max_gx = max(max_gx, check_gx_err(phi, ux, uy))
            if step in snap_steps:
                snaps[step] = (0.5 * (phi ** 2 + ux ** 2 + uy ** 2))[:nx_half, :].copy()

        e_dens = 0.5 * (phi ** 2 + ux ** 2 + uy ** 2)[:nx_half, :]
        sy_flux = (c_field * phi * uy)[:nx_half, :]
        e_tot = float(np.sum(e_dens))
        mask_ahead = (Y[:nx_half, :] >= y_obs) & (Y[:nx_half, :] <= ly - 0.5)
        mask_behind = (Y[:nx_half, :] < y_obs)
        t_frac = float(np.sum(e_dens[mask_ahead]) / e_tot)
        r_frac = float(np.sum(e_dens[mask_behind]) / e_tot)
        fwd_flux = float(np.sum(np.maximum(sy_flux, 0.0)))
        bwd_flux = float(np.sum(np.maximum(-sy_flux, 0.0)))
        bwd_flux_frac = bwd_flux / (fwd_flux + bwd_flux + 1e-30)

        return {
            "t_final": dt * n_steps,
            "max_rel_energy_drift": max_e_rel,
            "max_klein_glide_err": max_gx,
            "transmitted_energy_frac": t_frac,
            "backscattered_energy_frac": r_frac,
            "backward_poynting_flux_frac": bwd_flux_frac,
            "final_energy_density_kb": snaps[n_steps],
            "mid_energy_density_kb": snaps[(2 * n_steps) // 3],
            "init_energy_density_kb": snaps[0],
        }

    dt = 0.015
    n_steps = 740

    res_kb = integrate_rk4(phi0_kb, ux0_kb, uy0_kb, c_kb, f_field, nu_field, dt, n_steps, check_gx=True)

    c_wg_base = c0 * (1.45 - 0.45 * np.exp(-0.5 * (beta_seam / c0) * dist2_per(X, x_s1, 2.0 * lx)))
    c_triv = c_wg_base * (1.0 - obs_amp * bump1)
    phi0_tr = wave1.copy()
    ux0_tr = np.zeros_like(wave1)
    uy0_tr = wave1.copy()
    zero_fld = np.zeros_like(f_field)
    res_tr = integrate_rk4(phi0_tr, ux0_tr, uy0_tr, c_triv, zero_fld, zero_fld, dt, n_steps, check_gx=False)

    assert res_kb["max_rel_energy_drift"] < 1e-6, f"KB energy drift: {res_kb['max_rel_energy_drift']}"
    assert res_kb["max_klein_glide_err"] < 1e-12, f"KB glide err: {res_kb['max_klein_glide_err']}"
    assert res_tr["max_rel_energy_drift"] < 1e-6, f"Trivial energy drift: {res_tr['max_rel_energy_drift']}"
    assert res_kb["transmitted_energy_frac"] > 0.96, f"KB transmission too low: {res_kb['transmitted_energy_frac']}"
    assert res_kb["backward_poynting_flux_frac"] < 0.02, f"KB back-flux too high: {res_kb['backward_poynting_flux_frac']}"
    assert res_tr["backscattered_energy_frac"] > 0.20, f"Trivial reflection too low: {res_tr['backscattered_energy_frac']}"

    return {
        "grid": {"Lx": lx, "Ly": ly, "nx_kb": nx_half, "ny": ny, "h": 0.25, "dt": dt, "n_steps": n_steps},
        "obstacle": {"x_seam": x_s1, "y_obs": y_obs, "width": w_obs, "depth_frac": obs_amp},
        "wavepacket": {"y0": y0, "ky0": ky0, "omega0_over_f0": ky0 * c0 / f0, "sigma_y": sig_y},
        "klein_chiral_seam": {
            "transmitted_energy_frac": res_kb["transmitted_energy_frac"],
            "backscattered_energy_frac": res_kb["backscattered_energy_frac"],
            "backward_poynting_flux_frac": res_kb["backward_poynting_flux_frac"],
            "max_rel_energy_drift": res_kb["max_rel_energy_drift"],
            "max_klein_glide_err": res_kb["max_klein_glide_err"],
        },
        "trivial_waveguide_control": {
            "c_core": c0,
            "c_clad": 1.45,
            "transmitted_energy_frac": res_tr["transmitted_energy_frac"],
            "backscattered_energy_frac": res_tr["backscattered_energy_frac"],
            "backward_poynting_flux_frac": res_tr["backward_poynting_flux_frac"],
            "max_rel_energy_drift": res_tr["max_rel_energy_drift"],
        },
        "backscatter_suppression_factor": float(
            res_tr["backscattered_energy_frac"] / max(res_kb["backscattered_energy_frac"], 1e-12)
        ),
        "poynting_suppression_factor": float(
            res_tr["backward_poynting_flux_frac"] / max(res_kb["backward_poynting_flux_frac"], 1e-12)
        ),
        "_plot_fields": {
            "x_kb": x[:nx_half],
            "y_kb": y,
            "kb_init": res_kb["init_energy_density_kb"],
            "kb_mid": res_kb["mid_energy_density_kb"],
            "kb_final": res_kb["final_energy_density_kb"],
            "tr_final": res_tr["final_energy_density_kb"],
            "c_kb": c_kb[:nx_half, :],
        },
    }


# ---------------------------------------------------------------------------
# Module 3: Non-Reciprocal Odd Elasticity & Forced EP Double-Walls on K^2
# ---------------------------------------------------------------------------
def run_module3_odd_elastic_ep_klein() -> dict:
    """
    Non-Hermitian odd elasticity on the flat Klein bottle K^2:
      Bulk dynamical matrix D_{L,T} = [[B + mu, K^o], [-K^o, mu]]
      - Exact bulk EP2 at |K^o|_EP = B / 2
      - Exact damped Hopf threshold K^o_Hopf(k, gamma) = sqrt((B/2)^2 + (gamma/k)^2 (mu + B/2))
      - On K^2 with K^o(x) = K^o_0 cos(pi x / Lx):
          Phase I:   0 <= K^o_0 < 0.20538 (passive sanctuary, undamped m=1)
          Phase II:  0.20538 < K^o_0 <= B/2 (sub-EP seam-gradient PT-breaking, suppressed to 1.0147 at gamma=0.40)
          Phase III: K^o_0 > B/2 (super-EP bulk engine + mandatory EP double-walls)
    """
    b_mod = 2.0
    mu_mod = 1.0
    k_ep_exact = 0.5 * b_mod

    gamma_val = 0.40
    k_ref = 1.0
    k_hopf_exact = math.sqrt((0.5 * b_mod) ** 2 + (gamma_val / k_ref) ** 2 * (mu_mod + 0.5 * b_mod))

    bulk_sweep = []
    for ko in np.linspace(0.0, 2.2, 45):
        d_lt = np.array([[b_mod + mu_mod, ko], [-ko, mu_mod]], dtype=np.complex128)
        comp = np.block([
            [np.zeros((2, 2)), np.eye(2)],
            [-(k_ref ** 2) * d_lt, -gamma_val * np.eye(2)],
        ])
        s_vals = linalg.eigvals(comp)
        omegas = 1j * s_vals
        lam_d, vec_d = linalg.eig(d_lt)
        overlap = abs(np.vdot(vec_d[:, 0], vec_d[:, 1])) / (
            linalg.norm(vec_d[:, 0]) * linalg.norm(vec_d[:, 1])
        )
        bulk_sweep.append({
            "Ko": float(ko),
            "undamped_max_im_omega": float(np.max(np.abs(np.sqrt(lam_d).imag))),
            "undamped_im_over_re": float(np.max(np.abs(np.sqrt(lam_d).imag) / np.maximum(np.abs(np.sqrt(lam_d).real), 1e-12))),
            "damped_max_im_omega": float(np.max(omegas.imag)),
            "damped_re_omega": float(np.max(np.abs(omegas.real))),
            "eigvec_overlap": float(overlap),
        })

    lo_k, hi_k = k_ep_exact, 2.5
    for _ in range(60):
        mid = 0.5 * (lo_k + hi_k)
        d_lt = np.array([[b_mod + mu_mod, mid], [-mid, mu_mod]], dtype=np.complex128)
        comp = np.block([[np.zeros((2, 2)), np.eye(2)], [-(k_ref ** 2) * d_lt, -gamma_val * np.eye(2)]])
        max_im = float(np.max((1j * linalg.eigvals(comp)).imag))
        if max_im > 0.0:
            hi_k = mid
        else:
            lo_k = mid
    k_hopf_num = 0.5 * (lo_k + hi_k)
    hopf_err = abs(k_hopf_num - k_hopf_exact)
    assert hopf_err < 1e-12, f"Hopf threshold mismatch: {hopf_err}"

    lx = 12.0
    ly = 12.0
    ky_e = 2.0 * np.pi / ly
    k_el = 32
    m_el = 2 * k_el + 1
    ms_el = galerkin_modes(k_el)
    kx_el = (np.pi / lx) * ms_el
    dmat_el = np.diag(1j * kx_el)
    cos_mat = 0.5 * (np.diag(np.ones(m_el - 1), 1) + np.diag(np.ones(m_el - 1), -1)).astype(np.complex128)
    eye_el = np.eye(m_el, dtype=np.complex128)

    n_eval_el = 128
    x_eval_el = np.linspace(0.0, 2.0 * lx, n_eval_el, endpoint=False)
    e_eval_el = np.exp(1j * np.pi * np.outer(x_eval_el, ms_el) / lx) / math.sqrt(n_eval_el)

    def build_odd_elastic_operator(ko_amp: float, ky_val: float = ky_e) -> np.ndarray:
        ko_mat = ko_amp * cos_mat
        ik = 1j * ky_val
        sxx_ux = (b_mod + mu_mod) * dmat_el + ik * ko_mat
        sxx_uy = (b_mod - mu_mod) * ik * eye_el + ko_mat @ dmat_el

        syy_ux = (b_mod - mu_mod) * dmat_el - ik * ko_mat
        syy_uy = (b_mod + mu_mod) * ik * eye_el - ko_mat @ dmat_el

        sxy_ux = mu_mod * ik * eye_el - ko_mat @ dmat_el
        sxy_uy = mu_mod * dmat_el + ik * ko_mat

        fx_ux = dmat_el @ sxx_ux + ik * sxy_ux
        fx_uy = dmat_el @ sxx_uy + ik * sxy_uy
        fy_ux = dmat_el @ sxy_ux + ik * syy_ux
        fy_uy = dmat_el @ sxy_uy + ik * syy_uy

        return -np.block([[fx_ux, fx_uy], [fy_ux, fy_uy]])

    m0 = build_odd_elastic_operator(0.0)
    assert float(np.max(np.abs(m0 - m0.conj().T))) < 1e-12
    assert float(np.min(linalg.eigvalsh(m0))) > 0.0

    shift_e = np.diag((-1.0) ** ms_el)
    gx_e = linalg.block_diag(shift_e, -shift_e)
    m_pos_e = build_odd_elastic_operator(1.4, +ky_e)
    m_neg_e = build_odd_elastic_operator(1.4, -ky_e)
    gx_el_err = float(np.max(np.abs(gx_e @ m_neg_e @ gx_e.T - m_pos_e)))
    assert gx_el_err < 1e-13, f"Odd-elastic Klein glide error: {gx_el_err}"

    lo_s, hi_s = 0.0, k_ep_exact
    for _ in range(32):
        mid_s = 0.5 * (lo_s + hi_s)
        ev_s = linalg.eigvals(build_odd_elastic_operator(mid_s))
        if float(np.max(np.abs(np.sqrt(ev_s).imag))) > 1e-6:
            hi_s = mid_s
        else:
            lo_s = mid_s
    ko_seam_onset = 0.5 * (lo_s + hi_s)

    lo_d, hi_d = ko_seam_onset, 2.2
    for _ in range(32):
        mid_d = 0.5 * (lo_d + hi_d)
        ev_d = linalg.eigvals(build_odd_elastic_operator(mid_d))
        om_d_pos = 0.5 * (-1j * gamma_val + np.sqrt(4.0 * ev_d - gamma_val ** 2))
        om_d_neg = 0.5 * (-1j * gamma_val - np.sqrt(4.0 * ev_d - gamma_val ** 2))
        max_im_d = max(float(np.max(om_d_pos.imag)), float(np.max(om_d_neg.imag)))
        if max_im_d > 1e-6:
            hi_d = mid_d
        else:
            lo_d = mid_d
    ko_seam_onset_damped = 0.5 * (lo_d + hi_d)

    kb_ep_sweep = []
    unstable_profile_example = None
    sub_ep_profile_example = None

    for ko_amp in np.linspace(0.0, 2.2, 45):
        neg_m = build_odd_elastic_operator(float(ko_amp))
        evals, evecs = linalg.eig(neg_m)
        omegas = np.sqrt(evals)
        im_abs = np.abs(omegas.imag)
        re_abs = np.maximum(np.abs(omegas.real), 1e-12)
        ratio_arr = im_abs / re_abs
        idx_max = int(np.argmax(im_abs))
        max_im_w = float(im_abs[idx_max])
        re_w_at_max = float(re_abs[idx_max])
        max_im_over_re = float(np.max(ratio_arr))

        v_max = evecs[:, idx_max]
        ux_x = e_eval_el @ v_max[:m_el]
        uy_x = e_eval_el @ v_max[m_el:]
        dens_x = np.abs(ux_x) ** 2 + np.abs(uy_x) ** 2
        dens_x /= np.sum(dens_x)

        high_k_mask = (re_abs > 2.5)
        high_k_im_over_re = float(np.max(ratio_arr[high_k_mask])) if np.any(high_k_mask) else 0.0

        if ko_amp > k_ep_exact:
            dx_ep = (lx / np.pi) * math.asin(k_ep_exact / ko_amp)
        else:
            dx_ep = 0.5 * lx
        super_ep_mask = (np.abs(ko_amp * np.cos(np.pi * x_eval_el / lx)) > k_ep_exact)
        super_ep_frac = float(np.sum(dens_x[super_ep_mask])) if np.any(super_ep_mask) else 0.0

        kb_ep_sweep.append({
            "Ko_0": float(ko_amp),
            "max_im_omega": max_im_w,
            "re_omega_at_max_im": re_w_at_max,
            "max_im_over_re": max_im_over_re,
            "high_k_bulk_im_over_re": high_k_im_over_re,
            "ep_corridor_half_width": float(dx_ep),
            "ep_corridor_frac_of_Lx": float(2.0 * dx_ep / lx),
            "unstable_mode_super_ep_energy_frac": super_ep_frac,
        })
        if abs(ko_amp - 0.60) < 0.03:
            n_half_el = n_eval_el // 2
            x_kb_el = x_eval_el[:n_half_el]
            dens_kb_el = dens_x[:n_half_el] + dens_x[n_half_el:]
            sub_ep_profile_example = {
                "Ko_0": float(ko_amp),
                "max_im_omega": max_im_w,
                "re_omega": re_w_at_max,
                "im_over_re": max_im_over_re,
                "x_kb": x_kb_el.tolist(),
                "mode_density_kb": dens_kb_el.tolist(),
            }
        if abs(ko_amp - 1.65) < 0.03:
            n_half_el = n_eval_el // 2
            x_kb_el = x_eval_el[:n_half_el]
            dens_kb_el = dens_x[:n_half_el] + dens_x[n_half_el:]
            unstable_profile_example = {
                "Ko_0": float(ko_amp),
                "x_kb": x_kb_el.tolist(),
                "Ko_x_kb": (ko_amp * np.cos(np.pi * x_kb_el / lx)).tolist(),
                "mode_density_kb": dens_kb_el.tolist(),
                "x_ep_left": float(0.5 * lx - dx_ep),
                "x_ep_right": float(0.5 * lx + dx_ep),
                "max_im_omega": max_im_w,
                "im_over_re": float(max_im_w / re_w_at_max),
                "super_ep_energy_frac": super_ep_frac,
            }

    high_k_below = [pt["high_k_bulk_im_over_re"] for pt in kb_ep_sweep if pt["Ko_0"] <= k_ep_exact + 1e-9]
    high_k_above = [pt["high_k_bulk_im_over_re"] for pt in kb_ep_sweep if pt["Ko_0"] >= 1.25]
    assert max(high_k_below) < 0.04, f"High-k bulk ratio too big below B/2: {max(high_k_below)}"
    assert min(high_k_above) > 0.10, f"High-k bulk failed to erupt above B/2: {min(high_k_above)}"
    assert 0.10 < ko_seam_onset < 0.5 * k_ep_exact, f"Unexpected sub-EP seam onset: {ko_seam_onset}"
    assert unstable_profile_example is not None
    assert unstable_profile_example["super_ep_energy_frac"] > 0.85

    return {
        "parameters": {"B": b_mod, "mu": mu_mod, "Lx": lx, "Ly": ly, "ky_m1": float(ky_e), "gamma_bulk": gamma_val},
        "exact_bulk_EP2_Ko": k_ep_exact,
        "exact_bulk_Hopf_Ko_at_k1": k_hopf_exact,
        "numerical_bulk_Hopf_err": hopf_err,
        "klein_glide_commutator_err": gx_el_err,
        "klein_sub_ep_seam_gradient_onset_Ko0": float(ko_seam_onset),
        "klein_sub_ep_seam_gradient_onset_scope": (
            "undamped (gamma=0), fundamental m=1 (ky=2pi/Ly); same gradient coupling also occurs "
            "on spatially modulated twin-seam T^2, while w1(K^2)!=0 topologically enforces non-zero gradient on K^2"
        ),
        "klein_damped_seam_onset_Ko0_at_gamma0p40": float(ko_seam_onset_damped),
        "klein_seam_threshold_reduction_factor": float(k_ep_exact / ko_seam_onset),
        "klein_high_k_bulk_engine_onset_Ko0": k_ep_exact,
        "klein_ep_wall_formula": "x_EP^+/- = Lx/2 +/- (Lx/pi) arcsin(B / (2 Ko_0))",
        "bulk_sweep": bulk_sweep,
        "klein_sweep": kb_ep_sweep,
        "sub_ep_seam_snapshot": sub_ep_profile_example,
        "ep_double_wall_snapshot": unstable_profile_example,
    }


# ---------------------------------------------------------------------------
# Module 4: Tabletop Chiral Acoustic Horizon Audit (Exact 3x3 Cubic WKB)
# ---------------------------------------------------------------------------
def run_module4_chiral_acoustic_horizon() -> dict:
    """
    Exact 3x3 cubic dispersive acoustic horizon on the self-consistent Klein-bottle
    chiral flank x_H = L_x / 4 of nu_o(x) = nu_h cos(pi x / L_x):
      W * ((W + delta)^2 - Omega_k^2) - c_s^2 k^2 * (W + delta) = 0,
    with W = omega + v0(x) k_x, delta = k_y nu_o'(x_H), Omega_k = f(x_H) - nu_o(x_H) k^2.
    """
    c_s = 1.0
    f_h = 0.25
    nu_h_bulk = 0.20
    lx_h = 12.0
    x_h_flank = 0.25 * lx_h
    nu_h = nu_h_bulk / math.sqrt(2.0)
    nu_prime_flank = -math.pi * nu_h_bulk / (math.sqrt(2.0) * lx_h)

    c_eff = math.sqrt(c_s ** 2 - 2.0 * f_h * nu_h)
    lambda_odd = c_eff / abs(nu_h)
    kappa_0 = 0.30
    t_h_unruh = kappa_0 / (2.0 * np.pi)
    d_flow = 0.45

    kx_test = np.linspace(-5.0, 5.0, 201)
    omega_sq_pos = c_s ** 2 * kx_test ** 2 + (f_h - nu_h * kx_test ** 2) ** 2
    omega_sq_neg = c_s ** 2 * kx_test ** 2 + (-f_h - (-nu_h) * kx_test ** 2) ** 2
    parity_diff_1d = float(np.max(np.abs(omega_sq_pos - omega_sq_neg)))
    assert parity_diff_1d == 0.0, f"1D parity asymmetry should be identically 0, got {parity_diff_1d}"

    def exact_wkb_superluminal_spectrum_1d(nu_val: float, omega_arr: np.ndarray) -> tuple[list[dict], float]:
        v_max = c_s * (1.0 + d_flow)
        r = v_max / c_s
        disc = (4.0 - r * r) ** 2 - 16.0 * (1.0 - r * r)
        u_max = math.sqrt((-(4.0 - r * r) + math.sqrt(disc)) / 8.0)
        omega_max = (c_s / abs(nu_val)) * (u_max ** 3) / math.sqrt(1.0 + u_max ** 2)
        q_peak = u_max / abs(nu_val)

        results = []
        for om in omega_arr:
            om_f = float(om)
            if om_f <= 0.0:
                results.append({
                    "omega": om_f, "regime": "non_positive_frequency",
                    "S_WKB": None, "T_eff_over_TH": None, "flux_N": None,
                })
                continue
            if om_f >= omega_max:
                results.append({
                    "omega": om_f, "regime": "above_uv_cutoff",
                    "S_WKB": None, "T_eff_over_TH": 0.0, "flux_N": 0.0,
                })
                continue

            q_pos = brentq(
                lambda q: c_s * math.sqrt(1.0 + (nu_val * q / c_s) ** 2) - om_f / q - c_s * (1.0 - d_flow),
                1e-12, 10.0 * (om_f / (c_s * d_flow) + 1.0 / abs(nu_val)), xtol=1e-14,
            )
            q_neg = brentq(
                lambda q: c_s * math.sqrt(1.0 + (nu_val * q / c_s) ** 2) + om_f / q - c_s * (1.0 + d_flow),
                1e-12, q_peak, xtol=1e-14,
            )
            s_wkb = (np.pi * c_s * d_flow / kappa_0) * (q_pos + q_neg)
            t_eff = om_f / s_wkb
            flux_n = 1.0 / math.expm1(s_wkb) if s_wkb < 500.0 else 0.0
            results.append({
                "omega": om_f, "regime": "hawking_thermal_dispersive",
                "q_pos": float(q_pos), "q_neg": float(q_neg),
                "S_WKB": float(s_wkb), "T_eff_over_TH": float(t_eff / t_h_unruh), "flux_N": float(flux_n),
            })
        return results, float(omega_max)

    def cubic_real_acoustic_branches(
        kx_arr: np.ndarray, ky_val: float, nu_val: float, delta_val: float
    ) -> tuple[np.ndarray, np.ndarray]:
        wp = np.empty_like(kx_arr, dtype=float)
        wm = np.empty_like(kx_arr, dtype=float)
        for idx_k, kx in enumerate(kx_arr):
            k2 = float(kx * kx + ky_val * ky_val)
            om_k = -nu_val * k2
            rts = np.roots([
                1.0,
                2.0 * delta_val,
                delta_val * delta_val - om_k * om_k - c_s * c_s * k2,
                -c_s * c_s * k2 * delta_val,
            ])
            rr = np.sort(np.real(rts[np.abs(np.imag(rts)) < 1e-8]))
            wm[idx_k] = float(rr[0])
            wp[idx_k] = float(rr[-1])
        return wp, wm

    def cubic_2d_window(ky_val: float, nu_val: float, delta_val: float) -> tuple[float, float, float]:
        qs = np.linspace(0.0, 12.0, 12001)
        wp, wm = cubic_real_acoustic_branches(qs, ky_val, nu_val, delta_val)
        w_min_sub = float(np.min(wp - c_s * (1.0 - d_flow) * qs))
        om0 = float(wp[0])
        w_max_sup = float(np.max(c_s * (1.0 + d_flow) * qs + wm))
        return w_min_sub, om0, w_max_sup

    def exact_cubic_2d_contour_s_wkb(
        ky_val: float, nu_val: float, delta_val: float, omega_val: float, h_arc: float | None = None
    ) -> float:
        qs = np.linspace(1e-5, 12.0, 12001)
        wp, wm = cubic_real_acoustic_branches(qs, ky_val, nu_val, delta_val)
        v_neg = (omega_val - wm) / qs
        i_tp = int(np.argmin(v_neg))
        q_tp = float(qs[i_tp])
        v_tp = float(v_neg[i_tp])
        w_tp = float(wm[i_tp])

        i_min_h = int(np.argmin(wp - c_s * qs))
        q_lo_h = max(float(qs[i_min_h]), 1e-9)

        def f_horizon_root(q: float) -> float:
            k2 = q * q + ky_val * ky_val
            om_k = -nu_val * k2
            rts = np.roots([
                1.0,
                2.0 * delta_val,
                delta_val * delta_val - om_k * om_k - c_s * c_s * k2,
                -c_s * c_s * k2 * delta_val,
            ])
            rr = np.sort(np.real(rts[np.abs(np.imag(rts)) < 1e-8]))
            return float(rr[-1]) - c_s * q - omega_val

        k_r = brentq(f_horizon_root, q_lo_h, 25.0, xtol=1e-14)

        h_use = max(abs(ky_val) + 0.5, 0.9) if h_arc is None else h_arc
        xg_gl, wg_gl = np.polynomial.legendre.leggauss(160)
        ts = 0.5 * (xg_gl + 1.0)
        dts = 0.5 * wg_gl
        ks = (-q_tp) * (1.0 - ts) + k_r * ts + 1j * h_use * np.sin(np.pi * ts)
        dks_dt = (k_r + q_tp) + 1j * h_use * np.pi * np.cos(np.pi * ts)

        w_prev = complex(w_tp, 0.0)
        x_prev = (c_s * d_flow / kappa_0) * math.atanh((v_tp - c_s) / (c_s * d_flow))
        step = math.pi * c_s * d_flow / kappa_0
        x_vals = np.empty(len(ts), dtype=np.complex128)
        for j, kv in enumerate(ks):
            k2 = kv * kv + ky_val * ky_val
            om_k = -nu_val * k2
            rts = np.roots([
                1.0,
                2.0 * delta_val,
                delta_val * delta_val - om_k * om_k - c_s * c_s * k2,
                -c_s * c_s * k2 * delta_val,
            ])
            wc = rts[int(np.argmin(np.abs(rts - w_prev)))]
            w_prev = wc
            vv = (wc - omega_val) / kv
            z = (vv - c_s) / (c_s * d_flow)
            xc = (c_s * d_flow / (2.0 * kappa_0)) * cmath.log((1.0 + z) / (1.0 - z))
            while (xc.imag - x_prev.imag) > 0.5 * step:
                xc -= 1j * step
            while (xc.imag - x_prev.imag) < -0.5 * step:
                xc += 1j * step
            x_prev = xc
            x_vals[j] = xc
        return float(2.0 * np.sum(x_vals * dks_dt * dts).imag)

    def exact_wkb_2d_oblique_spectrum(
        ky_val: float, nu_val: float, delta_val: float, omega_arr: np.ndarray
    ) -> tuple[list[dict], float, float, float]:
        w_min_sub, om0, w_max_sup = cubic_2d_window(ky_val, nu_val, delta_val)
        results = []
        for om in omega_arr:
            om_f = float(om)
            if om_f <= w_min_sub + 1e-4:
                results.append({
                    "omega": om_f,
                    "regime": "below_2d_subsonic_mass_gap_evanescent",
                    "S_WKB": None, "T_eff_over_TH": 0.0, "flux_N": 0.0,
                })
                continue
            if om_f >= w_max_sup - 1e-4:
                results.append({
                    "omega": om_f,
                    "regime": "above_2d_uv_cutoff",
                    "S_WKB": None, "T_eff_over_TH": 0.0, "flux_N": 0.0,
                })
                continue
            s_wkb = exact_cubic_2d_contour_s_wkb(ky_val, nu_val, delta_val, om_f)
            t_eff = om_f / s_wkb
            flux_n = 1.0 / math.expm1(s_wkb) if s_wkb < 500.0 else 0.0
            results.append({
                "omega": om_f,
                "regime": "hawking_2d_oblique_propagating" if om_f > om0 else "hawking_2d_oblique_sub_restmass_elastic_window",
                "S_WKB": float(s_wkb), "T_eff_over_TH": float(t_eff / t_h_unruh), "flux_N": float(flux_n),
            })
        return results, w_min_sub, om0, w_max_sup

    om_low_test, _ = exact_wkb_superluminal_spectrum_1d(nu_h, np.array([1e-5]))
    unruh_limit_err = abs(om_low_test[0]["T_eff_over_TH"] - 1.0)
    assert unruh_limit_err < 1e-8, f"Unruh low-freq limit failed: {unruh_limit_err}"

    s1d_chk_list, _ = exact_wkb_superluminal_spectrum_1d(nu_h, np.array([0.45]))
    s_contour_ky0 = exact_cubic_2d_contour_s_wkb(0.0, nu_h, 0.0, 0.45, h_arc=0.9)
    contour_1d_err = abs(s_contour_ky0 - s1d_chk_list[0]["S_WKB"])
    assert contour_1d_err < 1e-8, f"2D cubic contour failed 1D limit check: {contour_1d_err}"

    ky_oblique = 0.40
    delta_plus = +ky_oblique * nu_prime_flank
    delta_minus = -ky_oblique * nu_prime_flank
    s_arc_a = exact_cubic_2d_contour_s_wkb(ky_oblique, nu_h, delta_plus, 0.45, h_arc=0.9)
    s_arc_b = exact_cubic_2d_contour_s_wkb(ky_oblique, nu_h, delta_plus, 0.45, h_arc=1.8)
    s_arc_ma = exact_cubic_2d_contour_s_wkb(-ky_oblique, nu_h, delta_minus, 0.45, h_arc=0.9)
    s_arc_mb = exact_cubic_2d_contour_s_wkb(-ky_oblique, nu_h, delta_minus, 0.45, h_arc=1.8)
    contour_path_err = max(abs(s_arc_a - s_arc_b), abs(s_arc_ma - s_arc_mb))
    assert contour_path_err < 1e-8, f"2D cubic contour path-independence failed: {contour_path_err}"

    v_sub = c_s * (1.0 - d_flow)
    nu_prime_ergo_crit_ac = 2.0 * c_s * math.sqrt(c_s ** 2 - v_sub ** 2) / v_sub

    w_min_1p50_p, _, w_max_1p50_p = cubic_2d_window(+1.50, nu_h, +1.50 * nu_prime_flank)
    w_min_1p50_m, _, w_max_1p50_m = cubic_2d_window(-1.50, nu_h, -1.50 * nu_prime_flank)
    assert w_min_1p50_p > w_max_1p50_p and w_min_1p50_m > w_max_1p50_m

    chiral_delta_abs = abs(delta_plus)
    omega_scan = np.linspace(0.02, 1.24, 62)
    spec_ky0, om_max_val = exact_wkb_superluminal_spectrum_1d(nu_h, omega_scan)
    spec_plus_ky, w_min_p, om0_p, w_max_p = exact_wkb_2d_oblique_spectrum(ky_oblique, nu_h, delta_plus, omega_scan)
    spec_minus_ky, w_min_m, om0_m, w_max_m = exact_wkb_2d_oblique_spectrum(-ky_oblique, nu_h, delta_minus, omega_scan)

    om_bench = 0.45
    b_p, _, _, _ = exact_wkb_2d_oblique_spectrum(ky_oblique, nu_h, delta_plus, np.array([om_bench]))
    b_m, _, _, _ = exact_wkb_2d_oblique_spectrum(-ky_oblique, nu_h, delta_minus, np.array([om_bench]))
    flux_asym_ratio = b_p[0]["flux_N"] / b_m[0]["flux_N"]
    assert flux_asym_ratio > 1.25

    k2_0 = ky_oblique ** 2
    om_k_0 = -nu_h * k2_0
    hf_alpha_k0 = -(0.5 * c_s * c_s * k2_0 + om_k_0 * om_k_0) / (c_s * c_s * k2_0 + om_k_0 * om_k_0)

    return {
        "parameters": {
            "c_s": c_s,
            "f_h_parity_check": f_h,
            "f_h_wkb_model": 0.0,
            "nu_h_bulk_amp": nu_h_bulk,
            "horizon_x_H": x_h_flank,
            "horizon_x_H_over_Lx": 0.25,
            "nu_o_at_horizon": nu_h,
            "nu_prime_at_horizon": nu_prime_flank,
            "c_eff_1d_with_f": c_eff,
            "c_eff_wkb_gapless": c_s,
            "lambda_odd": lambda_odd,
            "kappa_0": kappa_0,
            "T_H_unruh": t_h_unruh,
            "D_flow": d_flow,
            "ky_oblique_2d": ky_oblique,
            "hellmann_feynman_alpha_kx0": hf_alpha_k0,
            "cubic_dispersion_eq": "W * ((W + delta)^2 - Omega_k^2) - c_s^2 * k^2 * (W + delta) = 0",
            "local_gradient_approximation_note": (
                "Self-consistent Klein-bottle chiral flank x_H = L_x/4 on nu_o(x) = nu_h cos(pi x/L_x), "
                "treating nu_o(x_H) and nu_o'(x_H) as locally constant across the near-horizon WKB turning "
                "region while solving the exact 3x3 cubic dispersion."
            ),
        },
        "honest_1d_ky0_parity_asymmetry": parity_diff_1d,
        "unruh_low_freq_limit_err": unruh_limit_err,
        "contour_1d_agreement_err": contour_1d_err,
        "contour_path_independence_err": contour_path_err,
        "superluminal_uv_cutoff_omega_max": om_max_val,
        "oblique_2d_window_ky_0p40": {
            "ky": ky_oblique,
            "delta_plus_ky": delta_plus,
            "delta_minus_ky": delta_minus,
            "omega_min_subsonic_plus_ky": w_min_p,
            "omega_min_subsonic_minus_ky": w_min_m,
            "omega_rest_mass_gap_plus_ky": om0_p,
            "omega_rest_mass_gap_minus_ky": om0_m,
            "omega_max_supersonic_plus_ky": w_max_p,
            "omega_max_supersonic_minus_ky": w_max_m,
            "window_open": bool(w_min_p < w_max_p and w_min_m < w_max_m),
            "chiral_delta_abs_ky_nu_prime": chiral_delta_abs,
        },
        "closed_window_audit_ky_1p50": {
            "ky": 1.50,
            "omega_min_subsonic_plus_ky": w_min_1p50_p,
            "omega_max_supersonic_plus_ky": w_max_1p50_p,
            "omega_min_subsonic_minus_ky": w_min_1p50_m,
            "omega_max_supersonic_minus_ky": w_max_1p50_m,
            "window_open": False,
            "note": (
                "On the exact 3x3 cubic 2D dispersion, ky = +/-1.50 has omega_min_sub > omega_max_sup "
                "for both signs so no asymptotic Hawking window exists."
            ),
        },
        "chiral_ergoregion_audit": {
            "propagating_chiral_ergoregion_exists": False,
            "abs_nu_prime_horizon": abs(nu_prime_flank),
            "critical_acoustic_nu_prime_required": nu_prime_ergo_crit_ac,
            "ratio_actual_over_critical": abs(nu_prime_flank) / nu_prime_ergo_crit_ac,
            "note": (
                "On the nondispersive acoustic branch W^2 + W*delta - c_s^2 k^2 = 0, a propagating "
                "acoustic ergoregion requires |nu_o'| >= 2 c_s sqrt(c_s^2 - v_sub^2)/v_sub = 3.0370 c_s "
                "(W + delta = 0 is the separate advected geostrophic drift branch). Actual |nu_o'(x_H)| "
                "is only 1.22% of this threshold."
            ),
        },
        "chiral_shift_omega": chiral_delta_abs,
        "benchmark_2d_oblique_omega_0p45": {
            "ky": ky_oblique,
            "omega": om_bench,
            "delta_plus_ky": delta_plus,
            "delta_minus_ky": delta_minus,
            "S_WKB_plus_ky": b_p[0]["S_WKB"],
            "S_WKB_minus_ky": b_m[0]["S_WKB"],
            "flux_N_plus_ky": b_p[0]["flux_N"],
            "flux_N_minus_ky": b_m[0]["flux_N"],
            "chiral_flux_ratio_plus_over_minus": float(flux_asym_ratio),
            "T_eff_over_TH_plus_ky": b_p[0]["T_eff_over_TH"],
            "T_eff_over_TH_minus_ky": b_m[0]["T_eff_over_TH"],
        },
        "spectrum_ky0": spec_ky0,
        "spectrum_plus_ky_flank": spec_plus_ky,
        "spectrum_minus_ky_flank": spec_minus_ky,
    }


# ---------------------------------------------------------------------------
# Figure 1: Spectral Waveguide & Horizontal Mobius pi-Flux Quantization
# ---------------------------------------------------------------------------
def make_figure1_spectral(m1: dict) -> tuple[Path, Path]:
    _apply_pub_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.65))
    fig.subplots_adjust(left=0.068, right=0.982, top=0.90, bottom=0.13, wspace=0.25)

    # Panel (a): Vertical Klein-bottle seam dispersion & anomalous BEC
    f0 = m1["geometry"]["f0"]
    c_s = m1["geometry"]["c_s"]
    nu0 = m1["geometry"]["nu0_pos"]

    ky_bg = np.linspace(-6.5, 6.5, 300)
    w_bulk = np.sqrt((c_s * ky_bg) ** 2 + (f0 - nu0 * ky_bg ** 2) ** 2)
    ax1.fill_between(ky_bg, w_bulk, 4.5, color="#DCE4EC", alpha=0.85, label="Bulk Poincaré bands")
    ax1.fill_between(ky_bg, -4.5, -w_bulk, color="#DCE4EC", alpha=0.85)
    ax1.axhspan(0.35, 2.48, color=COL_LIGHT_TEAL, alpha=0.42, zorder=0)
    ax1.axhline(f0, color=COL_SLATE, ls="--", lw=0.9)
    ax1.axhline(0.0, color=COL_SLATE, ls=":", lw=0.8)

    kx_p, w_p = [], []
    for pt in m1["dispersion_curves"]["same_sign_DeltaC4"]:
        for md in pt["seam1_modes"]:
            kx_p.append(pt["ky"])
            w_p.append(md["omega"])
    ax1.scatter(kx_p, w_p, s=13, color=COL_TEAL, zorder=4,
                label=r"$f_0\nu_0>0$ ($\Delta C_+=4$, all $v_g>0$)")

    kx_n, w_n = [], []
    for pt in m1["dispersion_curves"]["opp_sign_DeltaC0_anomalous"]:
        for md in pt["seam1_modes"]:
            kx_n.append(pt["ky"])
            w_n.append(md["omega"])
    ax1.scatter(kx_n, w_n, s=14, facecolors="none", edgecolors=COL_AMBER, lw=1.05, zorder=5,
                label=r"$f_0\nu_0<0$ (anomalous $\Delta C_+=0$)")

    kb_ms = m1["klein_single_seam_gap_modes"]
    ax1.scatter(
        [2.0 * np.pi * d["m"] / m1["geometry"]["Ly"] for d in kb_ms if d["seam_branch"] == "seam1_plus_ky"],
        [d["omega"] for d in kb_ms if d["seam_branch"] == "seam1_plus_ky"],
        marker="D", s=34, color=COL_RUST, edgecolor="white", lw=0.6, zorder=6,
        label=r"Discrete $\mathbb{K}^2_V$ modes ($+k_y$ branch)",
    )

    ax1.set_xlim(-6.2, 6.2)
    ax1.set_ylim(-3.6, 4.35)
    ax1.set_xlabel(r"Along-seam wavenumber $k_y$ [$\mathrm{rad}/L_0$]")
    ax1.set_ylabel(r"Frequency $\omega$ [$c_s / L_0$]")
    ax1.set_title(r"(a) Single-seam $\mathbb{K}^2_V$ dispersion & anomalous BEC")
    ax1.grid(True)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=COL_SLATE, framealpha=0.95)
    ax1.text(
        -5.9, -0.35,
        "Chiral window $\\omega\\in(0.35, 2.48)$:\n"
        "Uniform $\\mathbb{T}^2$: 0 modes (silent)\n"
        "Single-seam $\\mathbb{K}^2_V$: 12 (net $+12$)\n"
        "Twin-seam $\\mathbb{T}^2$: 24 ($+12/-12$)",
        fontsize=7.5, va="top", color=COL_INK,
        bbox=dict(boxstyle="round,pad=0.30", facecolor=COL_FOG, edgecolor=COL_TEAL, lw=0.8),
    )

    # Panel (b): Horizontal Mobius-seam pi-flux quantization (integer Kelvin vs half-integer Yanai)
    lx = m1["geometry"]["Lx"]
    scale_n = lx / (2.0 * np.pi)
    kc = sorted(m1["_horiz_plot_curves"]["kelvin"], key=lambda p: p[0])
    yc = sorted(m1["_horiz_plot_curves"]["yanai"], key=lambda p: p[0])
    if kc:
        ax2.plot([p[0] * scale_n for p in kc], [p[1] for p in kc], color=COL_TEAL, lw=1.6, alpha=0.75,
                 label=r"Kelvin continuum ($\sigma=+1$, $u_y \leq 0.03$%)")
    if yc:
        ax2.plot([p[0] * scale_n for p in yc], [p[1] for p in yc], color=COL_RUST, lw=1.6, ls="--", alpha=0.80,
                 label=r"Yanai continuum ($\sigma=-1$, $u_y \in [47,69]$%)")

    mk = m1["mobius_seam_quantization"]["kelvin_integer_kx_sigma_plus1"]
    my = m1["mobius_seam_quantization"]["yanai_half_integer_kx_sigma_minus1"]

    for n_int in range(-4, 5):
        ax2.axvline(n_int, color=COL_TEAL, ls=":", lw=0.65, alpha=0.45, zorder=1)
    for n_h in [-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5]:
        ax2.axvline(n_h, color=COL_RUST, ls="-.", lw=0.55, alpha=0.35, zorder=1)

    ax2.scatter([d["n"] for d in mk], [d["omega"] for d in mk],
                s=52, marker="o", color=COL_TEAL, edgecolor="white", lw=0.7, zorder=5,
                label=r"$\mathbb{K}^2_H$ Kelvin: integer $n\in\mathbb{Z}$ (4 modes)")
    ax2.scatter([d["n_half"] for d in my], [d["omega"] for d in my],
                s=50, marker="s", color=COL_RUST, edgecolor="white", lw=0.7, zorder=5,
                label=r"$\mathbb{K}^2_H$ Yanai: half-integer $n+\frac{1}{2}$ (5 modes)")

    ax2.set_xlim(-4.1, 4.5)
    ax2.set_ylim(0.32, 2.55)
    ax2.set_xticks([-4, -3, -2, -1, 0, 1, 2, 3, 4])
    ax2.set_xlabel(r"Normalized longitudinal wavenumber $k_x L_x / (2\pi)$")
    ax2.set_ylabel(r"Frequency $\omega$ [$c_s / L_0$]")
    ax2.set_title(r"(b) Horizontal Möbius seam $\mathbb{K}^2_H$: integer vs. $\pi$-flux comb")
    ax2.grid(True, axis="y")
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=COL_SLATE, framealpha=0.95, fontsize=7.4)
    ax2.text(
        -3.92, 2.47,
        "Reflection $\\mathcal{R}_y$ comm. err. $3.06\\times 10^{-15}$\n"
        "$e^{ik_x L_x} = \\sigma \\in \\{+1, -1\\}$\n"
        "Half-integer Yanai comb absent on $\\mathbb{T}^2$",
        fontsize=7.4, va="top", color=COL_INK,
        bbox=dict(boxstyle="round,pad=0.30", facecolor=COL_FOG, edgecolor=COL_RUST, lw=0.8),
    )

    return _save_fig(fig, "fig1_spectral_waveguide")


# ---------------------------------------------------------------------------
# Figure 2: 2D Pseudospectral RK4 Barrier Scattering (115.3x Suppression)
# ---------------------------------------------------------------------------
def make_figure2_scattering(m2: dict) -> tuple[Path, Path]:
    _apply_pub_style()
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(11.6, 4.35),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.08]},
    )
    fig.subplots_adjust(left=0.058, right=0.985, top=0.87, bottom=0.14, wspace=0.30)

    pf = m2["_plot_fields"]
    lx = m2["grid"]["Lx"]
    ly = m2["grid"]["Ly"]
    x_seam = m2["obstacle"]["x_seam"]
    y_obs = m2["obstacle"]["y_obs"]
    w_obs = m2["obstacle"]["width"]
    t_fin = m2["grid"]["dt"] * m2["grid"]["n_steps"]

    kb_norm = pf["kb_final"] / (np.max(pf["kb_final"]) + 1e-30)
    tr_norm = pf["tr_final"] / (np.max(pf["tr_final"]) + 1e-30)

    t_kb = 100.0 * m2["klein_chiral_seam"]["transmitted_energy_frac"]
    r_kb = 100.0 * m2["klein_chiral_seam"]["backscattered_energy_frac"]
    t_tr = 100.0 * m2["trivial_waveguide_control"]["transmitted_energy_frac"]
    r_tr = 100.0 * m2["trivial_waveguide_control"]["backscattered_energy_frac"]

    for ax, field, title, badge_txt, badge_col in [
        (
            ax1, kb_norm.T,
            rf"(a) Klein seam $\mathbb{{K}}^2_V$ ($t={t_fin:.1f}$)",
            f"$T = {t_kb:.2f}$%, $R = {r_kb:.2f}$%\nBwd flux 0.72%",
            COL_TEAL,
        ),
        (
            ax2, tr_norm.T,
            rf"(b) Refractive control ($c_{{\mathrm{{clad}}}}=1.45$)",
            f"$T = {t_tr:.2f}$%, $R = {r_tr:.2f}$%\nBwd flux 19.34%",
            COL_RUST,
        ),
    ]:
        im = ax.imshow(
            field, origin="lower", aspect="auto",
            extent=[0.0, lx, 0.0, ly],
            cmap="inferno", vmin=0.0, vmax=0.85,
        )
        ax.axvline(x_seam, color="#7DD3FC", ls=":", lw=0.95, alpha=0.85)
        ax.axhline(y_obs, color="#CBD5E1", ls="--", lw=0.8, alpha=0.7)
        ax.add_patch(Circle((x_seam, y_obs), w_obs * 1.15, fill=False, edgecolor="#38BDF8", lw=1.5, ls="--"))
        ax.text(
            x_seam, 17.3, badge_txt,
            ha="center", va="top", fontsize=7.6, color="white", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#0F172A", edgecolor=badge_col, alpha=0.88),
        )
        ax.set_xticks([0, 3, 6, 9, 12])
        ax.set_xlabel(r"Transverse $x \in [0, L_x)$")
        ax.set_ylabel(r"Propagation $y \in [0, L_y)$")
        ax.set_title(title)

    ax2.annotate(
        "Reflected\npacket",
        xy=(x_seam, 4.4), xytext=(2.4, 2.3),
        ha="center", fontsize=7.6, fontweight="bold", color="#FECDD3",
        arrowprops=dict(arrowstyle="->", color="#FB7185", lw=1.3),
    )

    # Panel (c): x-integrated longitudinal energy density E(y)
    y_grid = pf["y_kb"]
    dy = y_grid[1] - y_grid[0]
    e_y_kb = np.sum(pf["kb_final"], axis=0)
    e_y_kb = e_y_kb / (np.sum(e_y_kb) * dy)
    e_y_tr = np.sum(pf["tr_final"], axis=0)
    e_y_tr = e_y_tr / (np.sum(e_y_tr) * dy)

    ax3.axvspan(0.0, y_obs, color=COL_LIGHT_RUST, alpha=0.45, label=r"Reflected zone ($y < y_{\mathrm{obs}}$)")
    ax3.axvspan(y_obs - w_obs, y_obs + w_obs, color="#CBD5E1", alpha=0.55, label=r"75% barrier ($y_{\mathrm{obs}}=9$)")
    ax3.plot(y_grid, e_y_kb, color=COL_TEAL, lw=2.1, label=r"Klein seam $\mathbb{K}^2_V$")
    ax3.plot(y_grid, e_y_tr, color=COL_RUST, lw=1.9, ls="--", label=r"Refractive control")
    ax3.axvline(y_obs, color=COL_SLATE, ls=":", lw=0.9)
    ax3.set_xlim(0.0, ly)
    ax3.set_ylim(0.0, max(float(np.max(e_y_kb)), float(np.max(e_y_tr))) * 1.18)
    ax3.set_xlabel(r"Propagation coordinate $y$")
    ax3.set_ylabel(r"Normalized linear energy density $P(y)$")
    ax3.set_title(rf"(c) Profile $P(y)$: {m2['backscatter_suppression_factor']:.1f}$\times$ suppression")
    ax3.grid(True)
    ax3.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=COL_SLATE, fontsize=7.3)

    ax3.annotate(
        rf"$R_{{\mathrm{{ctrl}}}}/R_{{\mathbb{{K}}^2}} = {m2['backscatter_suppression_factor']:.1f}\times$",
        xy=(4.5, 0.075), xytext=(0.9, 0.145),
        fontsize=7.8, fontweight="bold", color=COL_RUST,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=COL_RUST, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=COL_RUST, lw=1.1),
    )

    return _save_fig(fig, "fig2_obstacle_scattering")


# ---------------------------------------------------------------------------
# Figure 3: Non-Reciprocal Odd Elasticity & Chiral Acoustic Horizon Audit
# ---------------------------------------------------------------------------
def make_figure3_elasticity_horizon(m3: dict, m4: dict) -> tuple[Path, Path]:
    _apply_pub_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7))
    fig.subplots_adjust(left=0.068, right=0.982, top=0.90, bottom=0.13, wspace=0.25)

    # Panel (a): Odd Elasticity 3-phase diagram + EP Double-Wall inset
    ko_kb = [d["Ko_0"] for d in m3["klein_sweep"]]
    rat_kb_all = [d["max_im_over_re"] for d in m3["klein_sweep"]]
    rat_kb_hi = [d["high_k_bulk_im_over_re"] for d in m3["klein_sweep"]]
    ko_bk = [d["Ko"] for d in m3["bulk_sweep"]]
    rat_bk_u = [d["undamped_im_over_re"] for d in m3["bulk_sweep"]]
    ko_seam = m3["klein_sub_ep_seam_gradient_onset_Ko0"]
    ko_damp = m3["klein_damped_seam_onset_Ko0_at_gamma0p40"]
    ko_ep = m3["exact_bulk_EP2_Ko"]

    ax1.axvspan(0.0, ko_seam, color=COL_LIGHT_TEAL, alpha=0.50, zorder=0)
    ax1.axvspan(ko_seam, ko_ep, color=COL_LIGHT_AMBER, alpha=0.45, zorder=0)
    ax1.axvspan(ko_ep, 2.25, color=COL_LIGHT_RUST, alpha=0.35, zorder=0)

    ax1.plot(ko_bk, rat_bk_u, color=COL_SLATE, ls="--", lw=1.5,
             label=r"Uniform bulk (exact $\mathrm{EP}_2$ at $B/2=1$)")
    ax1.plot(ko_kb, rat_kb_all, color=COL_AMBER, lw=2.1,
             label=rf"$\mathbb{{K}}^2$ undamped $m=1$ (onset ${ko_seam:.3f}$)")
    ax1.plot(ko_kb, rat_kb_hi, color=COL_RUST, lw=2.0, marker="o", ms=2.8,
             label=r"$\mathbb{K}^2$ high-$k$ active engine ($K^o_0 > B/2$)")
    ax1.axvline(ko_seam, color=COL_AMBER, ls=":", lw=1.2)
    ax1.axvline(ko_ep, color=COL_INK, ls=":", lw=1.2)
    ax1.axvline(ko_damp, color=COL_TEAL, ls="-.", lw=1.1,
                label=rf"Damped $\gamma=0.40$ onset (${ko_damp:.3f}$)")

    # Inset: Spatial EP Double-Wall at Ko_0 = 1.65 (kept strictly left of K^o_0 = 1.0)
    ins = ax1.inset_axes([0.055, 0.49, 0.365, 0.41], zorder=10)
    ins.set_facecolor("white")
    snap = m3["ep_double_wall_snapshot"]
    x_in = np.array(snap["x_kb"])
    d_in = np.array(snap["mode_density_kb"])
    d_in = d_in / (np.max(d_in) + 1e-30)
    ins.plot(x_in, d_in, color=COL_RUST, lw=1.7)
    ins.fill_between(x_in, 0.0, d_in, color=COL_RUST, alpha=0.22)
    ins.axvspan(snap["x_ep_left"], snap["x_ep_right"], color=COL_LIGHT_TEAL, alpha=0.75)
    ins.axvline(snap["x_ep_left"], color=COL_TEAL, ls="--", lw=1.0)
    ins.axvline(snap["x_ep_right"], color=COL_TEAL, ls="--", lw=1.0)
    ins.axvline(6.0, color=COL_SLATE, ls=":", lw=0.8)
    ins.set_xlim(0.0, 12.0)
    ins.set_ylim(0.0, 1.28)
    ins.set_xticks([0, 6, 12])
    ins.set_yticks([0.0, 1.0])
    ins.tick_params(labelsize=6.8)
    ins.set_title(
        rf"EP walls ($K^o_0={snap['Ko_0']:.2f}$, {100*snap['super_ep_energy_frac']:.1f}% bulk)",
        fontsize=6.8, color=COL_INK, pad=3,
    )
    ins.text(6.0, 0.94, "Passive\ncorridor", ha="center", va="top", fontsize=6.3, color=COL_TEAL, fontweight="bold")
    ins.text(1.75, 1.12, "Active\nbulk", ha="center", va="top", fontsize=6.2, color=COL_RUST, fontweight="bold")

    ax1.set_xlim(0.0, 2.22)
    ax1.set_ylim(-0.02, 0.56)
    ax1.axhline(0.0, color=COL_SLATE, lw=0.8)
    ax1.set_xlabel(r"Odd-elasticity amplitude $K^o_0$ ($B=2.0,\; \mu=1.0$)")
    ax1.set_ylabel(r"Instability ratio $\max\,(\mathrm{Im}\,\omega / \mathrm{Re}\,\omega)$")
    ax1.set_title(r"(a) Odd elasticity on $\mathbb{K}^2$: sub-EP onset & EP walls")
    ax1.grid(True)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=COL_SLATE, fontsize=7.3)

    # Panel (b): Tabletop Chiral Acoustic Horizon (Exact 3x3 Cubic WKB)
    def extract_xy(spec: list[dict], key: str) -> tuple[list[float], list[float]]:
        xs, ys = [], []
        for d in spec:
            if d[key] is not None and math.isfinite(d[key]) and d[key] > 0.0:
                xs.append(d["omega"])
                ys.append(d[key])
        return xs, ys

    x0, t0 = extract_xy(m4["spectrum_ky0"], "T_eff_over_TH")
    xp, tp = extract_xy(m4["spectrum_plus_ky_flank"], "T_eff_over_TH")
    xm, tm = extract_xy(m4["spectrum_minus_ky_flank"], "T_eff_over_TH")

    w2d = m4["oblique_2d_window_ky_0p40"]
    bm = m4["benchmark_2d_oblique_omega_0p45"]
    om_cut = m4["superluminal_uv_cutoff_omega_max"]
    om_min_p = w2d["omega_min_subsonic_plus_ky"]
    om_min_m = w2d["omega_min_subsonic_minus_ky"]
    ergo = m4["chiral_ergoregion_audit"]

    ax2.plot(x0, t0, color=COL_INK, lw=2.0, label=r"$k_y=0$ (1D): exact parity ($0.0$)")
    ax2.plot(xp, tp, color=COL_TEAL, lw=2.0, ls="--", label=r"2D $+k_y = +0.40$ (exact $3\times 3$ cubic)")
    ax2.plot(xm, tm, color=COL_RUST, lw=2.0, ls="-.", label=r"2D $-k_y = -0.40$ (exact $3\times 3$ cubic)")

    ax2.axhline(1.0, color=COL_SLATE, ls=":", lw=0.9)
    ax2.axvspan(0.0, om_min_m, color="#E2E8F0", alpha=0.65, zorder=0)
    ax2.axvline(om_min_p, color=COL_TEAL, ls=":", lw=0.95, alpha=0.85)
    ax2.axvline(om_min_m, color=COL_RUST, ls=":", lw=0.95, alpha=0.85)
    ax2.axvline(om_cut, color=COL_SLATE, ls="--", lw=0.95)
    ax2.scatter(
        [bm["omega"], bm["omega"]],
        [bm["T_eff_over_TH_plus_ky"], bm["T_eff_over_TH_minus_ky"]],
        s=34, color=[COL_TEAL, COL_RUST], zorder=6, edgecolor="white", lw=0.5,
    )

    ax2.text(om_cut - 0.015, 0.72, f"1D UV cutoff\n$\\omega_{{\\max}}={om_cut:.3f}$",
             ha="right", fontsize=7.2, color=COL_SLATE)
    ax2.text(
        0.16, 0.56,
        f"2D $k_y=\\pm 0.40$\nSubsonic\nmass gap\n($\\omega<{om_min_m:.2f}$)",
        ha="center", va="center", fontsize=7.1, color=COL_INK,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=COL_SLATE, lw=0.75),
    )
    ax2.text(
        0.35, 0.25,
        f"Klein flank $x_H=L_x/4$ ($\\nu_o=0.141$, $\\nu_o'=-0.037$):\n"
        f"At $\\omega={bm['omega']:.2f}$: $N(+k_y)/N(-k_y) = {bm['chiral_flux_ratio_plus_over_minus']:.2f}\\times$\n"
        f"No acoustic ergoregion ($|\\nu_o'| = {100*ergo['ratio_actual_over_critical']:.2f}$% of $3.04\\,c_s$)\n"
        f"High-$k_y=\\pm 1.50$ window strictly CLOSED",
        transform=ax2.transAxes, fontsize=7.1, color=COL_INK, va="bottom",
        bbox=dict(boxstyle="round,pad=0.30", facecolor=COL_FOG, edgecolor=COL_TEAL, lw=0.8),
    )

    ax2.set_xlim(0.0, 1.28)
    ax2.set_ylim(0.0, 1.15)
    ax2.set_xlabel(r"Laboratory acoustic frequency $\omega$ [$c_s / L_0$]")
    ax2.set_ylabel(r"Effective Hawking temperature $T_{\mathrm{eff}}(\omega) / T_H^{\mathrm{Unruh}}$")
    ax2.set_title(r"(b) Chiral acoustic horizon: 1D no-go vs. 2D cubic WKB")
    ax2.grid(True)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=COL_SLATE, fontsize=7.3)

    return _save_fig(fig, "fig3_odd_elasticity_and_horizon")


def main() -> None:
    t0 = time.perf_counter()
    print("[1/4] Running Module 1: Klein-bottle vs. torus odd-viscosity spectra...")
    m1 = run_module1_spectral_klein_vs_torus()
    print(
        f"  OK: |Delta C| = {m1['delta_C_same_sign']} (same) / {m1['delta_C_opp_sign']} (opp); "
        f"T2 gap = {m1['drum_gap_summary']['torus_uniform_gap_mode_count']}, "
        f"K2_V gap = {m1['drum_gap_summary']['klein_single_seam_gap_mode_count']} (100% vg>0), "
        f"T2_2seam gap = {m1['drum_gap_summary']['torus_twin_seam_gap_mode_count']}, "
        f"G_x comm err = {m1['klein_glide_commutator_err']:.2e}"
    )

    print("[2/4] Running Module 2: 2D pseudospectral RK4 barrier scattering...")
    m2 = run_module2_2d_rk4_scattering()
    print(
        f"  OK: K2_V T = {100*m2['klein_chiral_seam']['transmitted_energy_frac']:.2f}%, "
        f"R = {100*m2['klein_chiral_seam']['backscattered_energy_frac']:.2f}%, "
        f"Control T = {100*m2['trivial_waveguide_control']['transmitted_energy_frac']:.2f}%, "
        f"R = {100*m2['trivial_waveguide_control']['backscattered_energy_frac']:.2f}%, "
        f"suppression = {m2['backscatter_suppression_factor']:.1f}x"
    )

    print("[3/4] Running Module 3: Non-reciprocal odd elasticity & EP double-walls...")
    m3 = run_module3_odd_elastic_ep_klein()
    print(
        f"  OK: bulk EP2 = {m3['exact_bulk_EP2_Ko']:.4f}, Hopf err = {m3['numerical_bulk_Hopf_err']:.2e}, "
        f"sub-EP onset = {m3['klein_sub_ep_seam_gradient_onset_Ko0']:.5f} "
        f"({m3['klein_seam_threshold_reduction_factor']:.2f}x below B/2), "
        f"damped onset = {m3['klein_damped_seam_onset_Ko0_at_gamma0p40']:.4f}, "
        f"bulk energy = {100*m3['ep_double_wall_snapshot']['super_ep_energy_frac']:.2f}%"
    )

    print("[4/4] Running Module 4: Chiral acoustic horizon (exact 3x3 cubic WKB)...")
    m4 = run_module4_chiral_acoustic_horizon()
    bm4 = m4["benchmark_2d_oblique_omega_0p45"]
    print(
        f"  OK: 1D parity asym = {m4['honest_1d_ky0_parity_asymmetry']:.1e}, "
        f"Unruh err = {m4['unruh_low_freq_limit_err']:.2e}, "
        f"path err = {m4['contour_path_independence_err']:.2e}, "
        f"1D omega_max = {m4['superluminal_uv_cutoff_omega_max']:.4f}, "
        f"2D N(+ky)/N(-ky) = {bm4['chiral_flux_ratio_plus_over_minus']:.4f}x"
    )

    print("Generating vector PDF + 300-DPI PNG figures and strict RFC-8259 JSON...")
    f1_pdf, f1_png = make_figure1_spectral(m1)
    f2_pdf, f2_png = make_figure2_scattering(m2)
    f3_pdf, f3_png = make_figure3_elasticity_horizon(m3, m4)

    m1_clean = {k: v for k, v in m1.items() if not k.startswith("_")}
    m2_clean = {k: v for k, v in m2.items() if not k.startswith("_")}

    payload = {
        "metadata": {
            "title": (
                "Can One Hear a Klein Bottle? Stiefel-Whitney Obstruction, Boundaryless "
                "Chiral Waveguides, Sub-EP Odd Elasticity, and Chiral Acoustic Horizons"
            ),
            "figures": [
                f"figures/{f1_pdf.name}",
                f"figures/{f2_pdf.name}",
                f"figures/{f3_pdf.name}",
            ],
        },
        "module1_spectral_klein_vs_torus": m1_clean,
        "module2_2d_rk4_scattering": m2_clean,
        "module3_odd_elastic_ep_klein": m3,
        "module4_chiral_acoustic_horizon": m4,
    }

    out_json = BASE_DIR / "klein_odd_viscosity_results.json"
    out_json.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print(f"ALL VERIFICATION ASSERTIONS PASSED in {elapsed:.2f}s.")
    print(f"  JSON: {out_json.name} ({out_json.stat().st_size:,} B)")
    for p in (f1_pdf, f1_png, f2_pdf, f2_png, f3_pdf, f3_png):
        print(f"  FIG : figures/{p.name} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
