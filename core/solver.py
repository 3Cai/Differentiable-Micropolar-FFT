"""
FFT-based Lippmann-Schwinger solvers for micropolar (Cosserat) homogenisation.

Provides three solver variants:
  fft_solver          — basic fixed-point iteration
  alm_fft_solver      — augmented Lagrangian (ALM) with arithmetic-mean ref.
  alm_fft_solver1     — ALM with user-specified reference-medium stiffness
                         multiplier r_alm and dynamic Greens tensor rebuild.

All three are compatible with torch.autograd for end-to-end differentiation.
"""

import torch
import numpy as np

from .utils import TensorUtils
from .material import MicropolarMaterial

_INF = float('inf')


class FFTSolver:
    """Encapsulates the FFT iterative solvers for a given material instance.

    Parameters
    ----------
    material : MicropolarMaterial
        Pre-built material with stiffnesses, reference media, and phase fields.
    """

    def __init__(self, material: MicropolarMaterial):
        self.mat = material
        self._greens = None  # lazy

    # ------------------------------------------------------------------
    # lazy Greens tensor for the default reference medium
    # ------------------------------------------------------------------
    @property
    def greens(self) -> dict:
        if self._greens is None:
            self._greens = self.mat.build_reference_greens()
        return self._greens

    # ------------------------------------------------------------------
    # plain FFT solver (basic fixed-point)
    # ------------------------------------------------------------------
    def solve_fft(self, dE: torch.Tensor, max_iter: int = 600,
                  tol: float = 1e-3) -> tuple:
        """Basic FFT fixed-point solver (Moulinec & Suquet 1998 style).

        Returns (T_hom, M_hom, E_hom, G_hom, t_i, m_i, e_i, gamma_i).
        """
        N, Nz = self.mat.N, self.mat.Nz
        A0, Ae, B0, Be = self.mat.A0, self.mat.Ae, self.mat.B0, self.mat.Be
        A0_tensor = self.mat.A0_tensor
        g = self.greens
        ddot = TensorUtils.ddot42
        fft, ifft = TensorUtils.fft, TensorUtils.ifft
        compute_err = TensorUtils.compute_error

        E = dE
        Gamma_avg = 1e-8 * torch.ones_like(E)

        # initial guess
        T0 = torch.einsum("ijkl,kl->ij", A0_tensor, E)
        e_i = E.view(3, 3, 1, 1, 1).expand(-1, -1, N, N, Nz)
        gamma_i = Gamma_avg.view(3, 3, 1, 1, 1).expand_as(e_i)
        t_i = ddot(Ae, e_i)
        m_i = ddot(Be, gamma_i)

        for iiter in range(max_iter + 1):
            tau_i   = t_i - ddot(A0, e_i)
            mu_i    = m_i - ddot(B0, gamma_i)
            tau0_i  = tau_i + T0.view(3, 3, 1, 1, 1)

            f_e_tilde     = (ddot(g['Gamma1'], fft(tau_i)) +
                             ddot(g['Gamma2'], fft(mu_i)) +
                             ddot(g['Lambda1'], fft(tau0_i)))
            f_gamma_tilde = (ddot(g['Gamma3'], fft(tau_i)) +
                             ddot(g['Gamma4'], fft(mu_i)) +
                             ddot(g['Lambda2'], fft(tau0_i)))

            e_i1     = torch.real(ifft(f_e_tilde)) + E.view(3, 3, 1, 1, 1).expand_as(e_i)
            gamma_i1 = torch.real(ifft(f_gamma_tilde)) + Gamma_avg.view(3, 3, 1, 1, 1).expand_as(gamma_i)

            t_i1 = ddot(Ae, e_i1)
            m_i1 = ddot(Be, gamma_i1)

            error = compute_err(e_i, e_i1, gamma_i, gamma_i1, t_i, t_i1, m_i, m_i1)
            if iiter > 0 and iiter % 200 == 0:
                print(f"  Iter {iiter}: Error = {error:.2e}")

            if error < tol and iiter > 1:
                print(f"  Converged in {iiter} iterations with error {error:.2e}")
                break
            if iiter == max_iter:
                print(f"  Warning: FFT did not converge. Final error: {error:.2e}")
                break

            e_i, gamma_i, t_i, m_i = e_i1.clone(), gamma_i1.clone(), t_i1.clone(), m_i1.clone()

        T_hom = torch.mean(t_i, dim=(-3, -2, -1))
        M_hom = torch.mean(m_i, dim=(-3, -2, -1))
        E_hom = torch.mean(e_i, dim=(-3, -2, -1))
        G_hom = torch.mean(gamma_i, dim=(-3, -2, -1))

        return T_hom, M_hom, E_hom, G_hom, t_i, m_i, e_i, gamma_i

    # ------------------------------------------------------------------
    # ALM solver (arithmetic-mean reference, fixed A_inv)
    # ------------------------------------------------------------------
    def solve_alm(self, dE: torch.Tensor, max_iter: int = 60000,
                  tol: float = 1e-4) -> tuple:
        """Augmented Lagrangian FFT solver.

        Uses arithmetic-mean reference medium and pre-inverted A_inv, B_inv.
        """
        N, Nz = self.mat.N, self.mat.Nz
        A0, Ae = self.mat.A0, self.mat.Ae
        B0, Be = self.mat.B0, self.mat.Be
        A_inv, B_inv = self.mat.A_inv, self.mat.B_inv
        g = self.greens
        ddot = TensorUtils.ddot42
        fft, ifft = TensorUtils.fft, TensorUtils.ifft

        E = dE.view(3, 3, 1, 1, 1).expand(-1, -1, N, N, Nz)
        Gamma_avg = torch.zeros_like(E)
        Gamma_avg[0, 1] = 1e-8 * E[0, 0]
        T0 = ddot(A0, E)

        e_i = E.clone()
        e_c_i = E.clone()
        gamma_i = Gamma_avg.clone()
        gamma_c_i = Gamma_avg.clone()
        t_c_i = torch.zeros_like(E)
        m_c_i = torch.zeros_like(E)

        _max_norm = lambda a: torch.max(torch.sqrt(torch.sum(a ** 2, dim=(0, 1))))

        for iiter in range(max_iter + 1):
            tau_i  = t_c_i - ddot(A0, e_c_i)
            mu_i   = m_c_i - ddot(B0, gamma_c_i)
            tau0_i = tau_i + T0

            f_e_tilde     = (ddot(g['Gamma1'], fft(tau_i)) +
                             ddot(g['Gamma2'], fft(mu_i)) +
                             ddot(g['Lambda1'], fft(tau0_i)))
            f_gamma_tilde = (ddot(g['Gamma3'], fft(tau_i)) +
                             ddot(g['Gamma4'], fft(mu_i)) +
                             ddot(g['Lambda2'], fft(tau0_i)))

            e_i1     = torch.real(ifft(f_e_tilde)) + E
            gamma_i1 = torch.real(ifft(f_gamma_tilde)) + Gamma_avg

            e_c_i1     = e_i1 + ddot(A_inv, t_c_i - ddot(Ae, e_i1))
            gamma_c_i1 = gamma_i1 + ddot(B_inv, m_c_i - ddot(Be, gamma_i1))

            t_c_i1 = t_c_i + ddot(A0, e_i1 - e_c_i1)
            m_c_i1 = m_c_i + ddot(B0, gamma_i1 - gamma_c_i1)

            t_i1 = ddot(Ae, e_i1)
            m_i1 = ddot(Be, gamma_i1)

            E_hom = torch.real(torch.mean(e_i1, dim=(-3, -2, -1)))
            G_hom = torch.real(torch.mean(gamma_i1, dim=(-3, -2, -1)))
            T_hom = torch.real(torch.mean(t_i1, dim=(-3, -2, -1)))
            M_hom = torch.real(torch.mean(m_i1, dim=(-3, -2, -1)))

            e1 = (_max_norm(e_i1 - e_c_i1) / np.linalg.norm(E_hom)).item()
            e2 = (_max_norm(gamma_i1 - gamma_c_i1) / np.linalg.norm(G_hom)).item()
            e3 = (_max_norm(t_i1 - t_c_i1) / np.linalg.norm(T_hom)).item()
            e4 = (_max_norm(m_i1 - m_c_i1) / np.linalg.norm(M_hom)).item()
            error = max(e1, e2, e3, e4)

            if iiter > 0 and iiter % 200 == 0:
                print(f"  Iter {iiter}: Error = {error:.2e}")

            if error < tol and iiter > 1:
                print(f"  Converged in {iiter} iterations with error {error:.2e}")
                break
            if iiter == max_iter:
                print(f"  Warning: ALM did not converge. Final error: {error:.2e}")
                break

            e_c_i, gamma_c_i, t_c_i, m_c_i = (e_c_i1.clone(), gamma_c_i1.clone(),
                                               t_c_i1.clone(), m_c_i1.clone())

        T_hom = torch.mean(t_c_i, dim=(-3, -2, -1))
        M_hom = torch.mean(m_c_i, dim=(-3, -2, -1))
        E_hom = torch.mean(e_c_i, dim=(-3, -2, -1))
        G_hom = torch.mean(gamma_c_i, dim=(-3, -2, -1))

        return T_hom, M_hom, E_hom, G_hom, t_i1, m_i1, e_i1, gamma_i1

    # ------------------------------------------------------------------
    # ALM solver with dynamic reference medium r_alm
    # ------------------------------------------------------------------
    def solve_alm_var(self, dE: torch.Tensor, r_alm: float,
                      max_iter: int = 600, tol: float = 1e-3) -> tuple:
        """ALM solver with user-defined reference-medium multiplier r_alm.

        Reference stiffness = r_alm × (phase-1 properties), Greens rebuilt on-demand.
        """
        N, Nz = self.mat.N, self.mat.Nz
        device = self.mat.device
        Ae, Be = self.mat.Ae, self.mat.Be
        ddot = TensorUtils.ddot42
        fft, ifft = TensorUtils.fft, TensorUtils.ifft

        # unpack phase-1 properties
        # (material stores them as fields but the constants are internal)
        # We recompute from the Greens-tensor interface
        lambda1 = 2. * self.mat.lambda0 - 0.  # fallback — we store A0_tensor directly
        # Instead, use the values from the A0_tensor / B0_tensor definition:
        # A0_tensor uses (lambda0, mu0, mu_c0) and B0 uses (l0, h0, hc0).
        # r_alm multiplies phase-1 properties, so build them from the stored fields.

        # Phase 1 is the matrix — use the mean properties scaled to isolate phase 1.
        # Since the original code hardcodes lambda1, mu1, ... we store them as part of material.
        # The cleanest way: pass phase-1 scalar constants from material.
        # For backward compat we extract from stored field means.
        lambda1_sc = self.mat.lambdas[self.mat.phase == 0.].mean().item()
        mu1_sc     = self.mat.mus[self.mat.phase == 0.].mean().item()
        mu_c1_sc   = self.mat.mu_cs[self.mat.phase == 0.].mean().item()
        l1_sc      = self.mat.ls[self.mat.phase == 0.].mean().item()
        h1_sc      = self.mat.hs[self.mat.phase == 0.].mean().item()
        hc1_sc     = self.mat.hcs[self.mat.phase == 0.].mean().item()

        lambda0_alm = r_alm * lambda1_sc
        mu0_alm     = r_alm * mu1_sc
        mu_c0_alm   = r_alm * mu_c1_sc
        l0_alm      = r_alm * l1_sc
        h0_alm      = r_alm * h1_sc
        hc0_alm     = r_alm * hc1_sc

        # Build ALM reference stiffness tensors
        I_ij_kl = torch.einsum('ij,kl->ijkl',
                               torch.eye(3, device=device),
                               torch.eye(3, device=device))
        I_ik_jl = torch.einsum('ik,jl->ijkl',
                               torch.eye(3, device=device),
                               torch.eye(3, device=device))
        I_il_jk = torch.einsum('il,jk->ijkl',
                               torch.eye(3, device=device),
                               torch.eye(3, device=device))

        A0_tensor_alm = (lambda0_alm * I_ij_kl +
                         (mu0_alm + mu_c0_alm) * I_ik_jl +
                         (mu0_alm - mu_c0_alm) * I_il_jk)
        B0_tensor_alm = (l0_alm * I_ij_kl +
                         (h0_alm + hc0_alm) * I_ik_jl +
                         (h0_alm - hc0_alm) * I_il_jk)

        A0_alm = A0_tensor_alm.view(3, 3, 3, 3, 1, 1, 1).expand_as(Ae)
        B0_alm = B0_tensor_alm.view(3, 3, 3, 3, 1, 1, 1).expand_as(Be)

        A_alm_inv = TensorUtils.invert_tensor_torch(A0_alm + Ae)
        B_alm_inv = TensorUtils.invert_tensor_torch(B0_alm + Be)

        # Greens for ALM reference medium
        g_alm = self.mat.get_greens_tensor(
            lambda0=lambda0_alm, mu0=mu0_alm, kappa0=mu_c0_alm,
            alpha0=l0_alm, beta0=h0_alm - hc0_alm, gamma0=h0_alm + hc0_alm,
        )

        # -- iteration -------------------------------------------------------
        E = dE.view(3, 3, 1, 1, 1).expand(-1, -1, N, N, Nz)
        Gamma_avg = torch.zeros_like(E)
        Gamma_avg[0, 1] = 1e-8 * E[0, 0]
        T0 = ddot(A0_alm, E)

        e_i = E.clone()
        e_c_i = E.clone()
        gamma_i = Gamma_avg.clone()
        gamma_c_i = Gamma_avg.clone()
        t_c_i = torch.zeros_like(E)
        m_c_i = torch.zeros_like(E)

        _max_norm = lambda a: torch.max(torch.sqrt(torch.sum(a ** 2, dim=(0, 1))))

        for iiter in range(max_iter + 1):
            tau_i  = t_c_i - ddot(A0_alm, e_c_i)
            mu_i   = m_c_i - ddot(B0_alm, gamma_c_i)
            tau0_i = tau_i + T0

            f_e_tilde     = (ddot(g_alm['Gamma1'], fft(tau_i)) +
                             ddot(g_alm['Gamma2'], fft(mu_i)) +
                             ddot(g_alm['Lambda1'], fft(tau0_i)))
            f_gamma_tilde = (ddot(g_alm['Gamma3'], fft(tau_i)) +
                             ddot(g_alm['Gamma4'], fft(mu_i)) +
                             ddot(g_alm['Lambda2'], fft(tau0_i)))

            e_i1     = torch.real(ifft(f_e_tilde)) + E
            gamma_i1 = torch.real(ifft(f_gamma_tilde)) + Gamma_avg

            e_c_i1     = e_i1 + ddot(A_alm_inv, t_c_i - ddot(Ae, e_i1))
            gamma_c_i1 = gamma_i1 + ddot(B_alm_inv, m_c_i - ddot(Be, gamma_i1))

            t_c_i1 = t_c_i + ddot(A0_alm, e_i1 - e_c_i1)
            m_c_i1 = m_c_i + ddot(B0_alm, gamma_i1 - gamma_c_i1)

            t_i1 = ddot(Ae, e_i1)
            m_i1 = ddot(Be, gamma_i1)

            E_hom = torch.real(torch.mean(e_i1, dim=(-3, -2, -1)))
            G_hom = torch.real(torch.mean(gamma_i1, dim=(-3, -2, -1)))
            T_hom = torch.real(torch.mean(t_i1, dim=(-3, -2, -1)))
            M_hom = torch.real(torch.mean(m_i1, dim=(-3, -2, -1)))

            e1 = (_max_norm(e_i1 - e_c_i1) / np.linalg.norm(E_hom)).item()
            e2 = (_max_norm(gamma_i1 - gamma_c_i1) / np.linalg.norm(G_hom)).item()
            e3 = (_max_norm(t_i1 - t_c_i1) / np.linalg.norm(T_hom)).item()
            e4 = (_max_norm(m_i1 - m_c_i1) / np.linalg.norm(M_hom)).item()
            error = max(e1, e2, e3, e4)

            if iiter > 0 and iiter % 20 == 0:
                print(f"  Iter {iiter}: Error = {error:.2e}")

            if error < tol and iiter > 1:
                print(f"  Converged in {iiter} iterations with error {error:.2e}")
                break
            if iiter == max_iter:
                print(f"  Warning: ALM(var) did not converge. Final error: {error:.2e}")
                break

            e_c_i, gamma_c_i, t_c_i, m_c_i = (e_c_i1.clone(), gamma_c_i1.clone(),
                                               t_c_i1.clone(), m_c_i1.clone())

        T_hom = torch.mean(t_c_i, dim=(-3, -2, -1))
        M_hom = torch.mean(m_c_i, dim=(-3, -2, -1))
        E_hom = torch.mean(e_c_i, dim=(-3, -2, -1))
        G_hom = torch.mean(gamma_c_i, dim=(-3, -2, -1))

        return T_hom, M_hom, E_hom, G_hom, t_i1, m_i1, e_i1, gamma_i1

    # ------------------------------------------------------------------
    # homogenised stiffness matrix
    # ------------------------------------------------------------------
    def get_hom_stiffness(self) -> torch.Tensor:
        """Compute 6×6 homogenised stiffness matrix via 6 unit-strain load cases."""
        print("Computing homogenised elastic stiffness matrix ...")
        device = self.mat.device
        homStiffness = torch.zeros(6, 6, device=device)

        E_cases = [torch.zeros(3, 3, device=device) for _ in range(6)]
        E_cases[0][0, 0] = 1.0
        E_cases[1][1, 1] = 1.0
        E_cases[2][2, 2] = 1.0
        E_cases[3][0, 1] = E_cases[3][1, 0] = 1.
        E_cases[4][1, 2] = E_cases[4][2, 1] = 1.
        E_cases[5][0, 2] = E_cases[5][2, 0] = 1.

        voigt_map = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]

        for i in range(6):
            T_hom, *_ = self.solve_alm(E_cases[i])
            for j in range(6):
                j1, j2 = voigt_map[j]
                homStiffness[j, i] = T_hom[j1, j2]

        print("Homogenised stiffness matrix:\n", homStiffness.cpu().numpy().round(4))
        return homStiffness
