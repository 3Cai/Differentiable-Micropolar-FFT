#!/usr/bin/env python3
"""
Size-effect benchmark — Differentiable Micropolar FFT Homogenisation.

This example reproduces the single-inclusion benchmark from the original
monolithic script standardFFT-linear-elastic2-1_alm_updated_3D_COS.py,
rewritten in a modular, importable architecture.

Run:
    python examples/size_effect_demo.py
"""

import os
import sys
import time

import torch

# ---------------------------------------------------------------------------
# Ensure the package root is on sys.path so `from core.…` resolves.
# ---------------------------------------------------------------------------
_pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _pkg_root not in sys.path:
    sys.path.insert(0, _pkg_root)

from core.material import MicropolarMaterial
from core.solver import FFTSolver
from utils.postprocess import PostProcessor


# ===========================================================================
# 1.  Device & precision
# ===========================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(torch.float64)
print(f"Using device: {DEVICE}")

# ===========================================================================
# 2.  Problem geometry & discretisation
# ===========================================================================
NDIM   = 3
N      = 2 ** 8 + 1    # in-plane resolution (odd)
Nz     = 1             # pseudo-3D
L      = 2.0
C_IDX  = (N - 1) // 2
RADIUS = 2 ** (-5)    # inclusion radius

# ===========================================================================
# 3.  Material definition — matrix (1) & inclusion (2)
# ===========================================================================
# Phase 1 (matrix) — stiff
lambda1, mu1, mu_c1 = 0.8, 0.8, 1.0
alpha0_1, gamma0_1, beta0_1 = 1e-4, 1.1e-4, 1e-4

# Phase 2 (inclusion) — compliant (very soft in couple stress)
lambda2, mu2, mu_c2 = 0.4, 0.4, 1.0
alpha0_2, gamma0_2, beta0_2 = 1e-4, 50e-4, 1e-4

material = MicropolarMaterial(
    ndim=NDIM, N=N, Nz=Nz, L=L,
    lambda1=lambda1, mu1=mu1, mu_c1=mu_c1,
    lambda2=lambda2, mu2=mu2, mu_c2=mu_c2,
    alpha0_1=alpha0_1, gamma0_1=gamma0_1, beta0_1=beta0_1,
    alpha0_2=alpha0_2, gamma0_2=gamma0_2, beta0_2=beta0_2,
    inclusion_radius=RADIUS,
    device=DEVICE,
)

# ===========================================================================
# 4.  Solver
# ===========================================================================
solver = FFTSolver(material)

# ===========================================================================
# 5.  Save directory
# ===========================================================================
save_dir = os.path.join(
    _pkg_root, "output", "size_effect",
    f"elastic2-1_3D_COS"
)
os.makedirs(save_dir, exist_ok=True)
save_name = os.path.join(save_dir, f"{N}_RB{RADIUS:.1e}_lc{material.lc1:.1e}")

# ===========================================================================
# 6.  Homogenisation (stiffness matrix)
# ===========================================================================
solver.get_hom_stiffness()

# ===========================================================================
# 7.  Applied macro-strain & solves
# ===========================================================================
E = torch.zeros(3, 3, device=DEVICE)
E[0, 0] = 1.0
E[1, 1] = -1.0

# --- 7a. Basic FFT solver ---
print(f"\n=== Basic FFT solver | N={N}, RB={RADIUS:.2e}, lc1={material.lc1:.2e} ===\n")
t0 = time.time()
T_hom, M_hom, E_hom, G_hom, t_i, m_i, e_i, gamma_i = solver.solve_fft(E)
print(f"FFT time: {time.time() - t0:.2f} s")

# --- 7b. ALM(var) solver ---
print(f"\n=== ALM(var) solver | N={N}, r_alm=0.9, RB={RADIUS:.2e} ===\n")
t0 = time.time()
r_alm_val = 0.9
T_hom_a, M_hom_a, E_hom_a, G_hom_a, \
    t_i_a, m_i_a, e_i_a, gamma_i_a = solver.solve_alm_var(E, r_alm=r_alm_val)
print(f"ALM(var) time: {time.time() - t0:.2f} s")

# ===========================================================================
# 8.  Post-processing  (uncomment to generate paper-style figures)
# ===========================================================================
# PostProcessor.plot_phase_distribution(save_name, material.phase, N, L)
# PostProcessor.post_process_results(
#     save_name, material.phase, N,
#     t_i_a, m_i_a, e_i_a, gamma_i_a, L=L,
# )

print("\nDone. All solvers completed successfully.")
