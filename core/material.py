"""
Micropolar (Cosserat) material definition and Greens-operator builder.

Encapsulates phase-field, multi-phase constitutive parameters, reference-medium
choice, and the closed-form Greens tensor for isotropic micropolar elasticity.
All tensors live on GPU / chosen device.
"""

import torch
import numpy as np

from .utils import TensorUtils

# ---------------------------------------------------------------------------
# helper: ∇ material-parameter field from two scalar constants and a phase mask
# ---------------------------------------------------------------------------


def _param_field(M1: float, M2: float, phase: torch.Tensor, device: torch.device):
    """M(x) = M1·(1-phase) + M2·phase  →  tensor of same spatial shape."""
    ones = torch.ones_like(phase)
    return M1 * ones * (1. - phase) + M2 * ones * phase


# ---------------------------------------------------------------------------
# MicropolarMaterial
# ---------------------------------------------------------------------------

class MicropolarMaterial:
    """Isotropic micropolar two-phase material with Greens-tensor precomputation.

    Parameters
    ----------
    ndim : int
        Spatial dimension (usually 3).
    N : int
        Grid points per in-plane direction (odd preferred).
    Nz : int
        Grid points in the thin direction (1 for pseudo-3D).
    L : float
        Physical domain size (domain = [0, L] × [0, L]).
    lambda1, mu1, mu_c1 : float
        Lamé constants for phase 1 (matrix).
    lambda2, mu2, mu_c2 : float
        Lamé constants for phase 2 (inclusion).
    alpha0_1, gamma0_1, beta0_1 : float
        Higher-order Cosserat moduli for phase 1.
    alpha0_2, gamma0_2, beta0_2 : float
        Higher-order Cosserat moduli for phase 2.
    inclusion_radius : float
        Normalised radius of circular inclusion.
    device : torch.device
        Target compute device.
    """

    def __init__(
        self,
        ndim: int,
        N: int,
        Nz: int,
        L: float,
        lambda1: float, mu1: float, mu_c1: float,
        lambda2: float, mu2: float, mu_c2: float,
        alpha0_1: float, gamma0_1: float, beta0_1: float,
        alpha0_2: float, gamma0_2: float, beta0_2: float,
        inclusion_radius: float,
        device: torch.device,
    ):
        self.ndim = ndim
        self.N = N
        self.Nz = Nz
        self.L = L
        self.device = device

        # characteristic lengths (formula from literature)
        self.lc1 = float(np.sqrt(gamma0_1 * (mu1 + mu_c1) / (4. * mu1 * mu_c1)))
        self.lc2 = float(np.sqrt(gamma0_2 * (mu2 + mu_c2) / (4. * mu2 * mu_c2)))

        # -- phase mask (circular inclusion) ---------------------------------
        self.phase = self._build_phase(inclusion_radius)

        # -- per-phase higher-order params -----------------------------------
        l1  = alpha0_1
        h1  = 0.5 * (gamma0_1 + beta0_1)
        hc1 = 0.5 * (gamma0_1 - beta0_1)
        l2  = alpha0_2
        h2  = 0.5 * (gamma0_2 + beta0_2)
        hc2 = 0.5 * (gamma0_2 - beta0_2)

        # -- spatially-varying material fields -------------------------------
        self.lambdas = _param_field(lambda1, lambda2, self.phase, device)
        self.mus     = _param_field(mu1, mu2, self.phase, device)
        self.mu_cs   = _param_field(mu_c1, mu_c2, self.phase, device)
        self.ls      = _param_field(l1, l2, self.phase, device)
        self.hs      = _param_field(h1, h2, self.phase, device)
        self.hcs     = _param_field(hc1, hc2, self.phase, device)

        # -- identity tensors ------------------------------------------------
        id_tensors = TensorUtils.identity_tensors(ndim, N, Nz, device)
        self._II = id_tensors['II']
        self._I4 = id_tensors['I4']
        self._I4rt = id_tensors['I4rt']

        # -- elastic stiffnesses Ae, Be --------------------------------------
        self.Ae = (self.lambdas * self._II +
                   (self.mus + self.mu_cs) * self._I4rt +
                   (self.mus - self.mu_cs) * self._I4)
        self.Be = (self.ls * self._II +
                   (self.hs + self.hcs) * self._I4rt +
                   (self.hs - self.hcs) * self._I4)

        # -- reference medium (arithmetic mean) ------------------------------
        lambda0 = (lambda1 + lambda2) / 2.
        mu0     = (mu1 + mu2) / 2.
        mu_c0   = (mu_c1 + mu_c2) / 2.
        l0      = (l1 + l2) / 2.
        h0      = (h1 + h2) / 2.
        hc0     = (hc1 + hc2) / 2.

        self.lambda0 = lambda0
        self.mu0     = mu0
        self.mu_c0   = mu_c0
        self.l0      = l0
        self.h0      = h0
        self.hc0     = hc0

        # 3×3×3×3 base tensors
        I_ij_kl = torch.einsum('ij,kl->ijkl',
                               torch.eye(ndim, device=device),
                               torch.eye(ndim, device=device))
        I_ik_jl = torch.einsum('ik,jl->ijkl',
                               torch.eye(ndim, device=device),
                               torch.eye(ndim, device=device))
        I_il_jk = torch.einsum('il,jk->ijkl',
                               torch.eye(ndim, device=device),
                               torch.eye(ndim, device=device))

        A0_tensor = (lambda0 * I_ij_kl +
                     (mu0 + mu_c0) * I_ik_jl +
                     (mu0 - mu_c0) * I_il_jk)
        B0_tensor = (l0 * I_ij_kl +
                     (h0 + hc0) * I_ik_jl +
                     (h0 - hc0) * I_il_jk)

        self.A0_tensor = A0_tensor
        self.B0_tensor = B0_tensor

        # expand to spatial field
        self.A0 = A0_tensor.view(3, 3, 3, 3, 1, 1, 1).expand_as(self.Ae)
        self.B0 = B0_tensor.view(3, 3, 3, 3, 1, 1, 1).expand_as(self.Be)

        # inverses of (A0 + Ae), (B0 + Be)
        self.A_inv = TensorUtils.invert_tensor_torch(self.A0 + self.Ae)
        self.B_inv = TensorUtils.invert_tensor_torch(self.B0 + self.Be)

    # ------------------------------------------------------------------
    # phase construction
    # ------------------------------------------------------------------
    def _build_phase(self, radius: float) -> torch.Tensor:
        N, Nz, L = self.N, self.Nz, self.L
        device = self.device
        center = L / 2.

        # physical coordinates
        x_phys, y_phys = torch.meshgrid(
            torch.linspace(0., L, N, device=device),
            torch.linspace(0., L, N, device=device),
            indexing='ij',
        )
        dist_sq = (x_phys - center) ** 2 + (y_phys - center) ** 2

        phase = torch.zeros(N, N, Nz, device=device)
        phase[dist_sq <= radius ** 2] = 1.
        return phase

    # ------------------------------------------------------------------
    # Greens operator
    # ------------------------------------------------------------------
    def get_greens_tensor(self,
                          lambda0: float,
                          mu0: float,
                          kappa0: float,
                          alpha0: float,
                          beta0: float,
                          gamma0: float) -> dict:
        """Build the six Fourier-domain Greens operators for isotropic micropolar media.

        Implementation follows the closed-form expressions of the user's
        original code (pseudo-3D, kz=0 enforced).
        """
        N, Nz, L = self.N, self.Nz, self.L
        device = self.device
        c_idx = (N - 1) // 2

        print("=" * 60)
        print("Computing micropolar Greens tensor (user-specified closed form) ...")

        # -- wavenumber grid (physical) --------------------------------------
        freq_int = torch.arange(-c_idx, c_idx + 1, dtype=torch.float64, device=device)
        freq_phys = freq_int * (2. * np.pi / L)
        kx, ky = torch.meshgrid(freq_phys, freq_phys, indexing='ij')
        kx = kx.unsqueeze(-1)  # [N, N, 1]
        ky = ky.unsqueeze(-1)
        kz = torch.zeros_like(kx)

        k = torch.stack([kx, ky, kz], dim=0)          # [3, N, N, 1]
        k2 = torch.einsum('ixyz,ixyz->xyz', k, k)     # [N, N, 1]
        zero_freq_mask = k2 == 0
        k2[zero_freq_mask] = 1.0

        # Kronecker delta & Levi-Civita
        eye3 = torch.eye(3, device=device)
        e3 = torch.zeros(3, 3, 3, device=device)
        e3[0, 1, 2] = e3[1, 2, 0] = e3[2, 0, 1] = 1
        e3[0, 2, 1] = e3[1, 0, 2] = e3[2, 1, 0] = -1

        # -- auxiliary constants ---------------------------------------------
        a = torch.sqrt(torch.tensor((4 * mu0 * kappa0) / (gamma0 * (mu0 + kappa0)),
                                    device=device, dtype=torch.float64))
        b = torch.sqrt(torch.tensor((4 * kappa0) / (alpha0 + beta0 + gamma0),
                                    device=device, dtype=torch.float64))
        c = torch.tensor(kappa0 / (mu0 * (mu0 + kappa0)),
                         device=device, dtype=torch.float64)
        d = torch.tensor((lambda0 + mu0) / (mu0 * (lambda0 + 2 * mu0)),
                         device=device, dtype=torch.float64)
        g = torch.tensor(gamma0 / (4 * mu0 ** 2),
                         device=device, dtype=torch.float64)
        h = torch.tensor((mu0 + kappa0) / (4 * mu0 * kappa0),
                         device=device, dtype=torch.float64)
        r = torch.tensor(1 / (4 * kappa0),
                         device=device, dtype=torch.float64)

        # -- G_lk, H_lk ------------------------------------------------------
        k_lk    = torch.einsum('lxyz,kxyz->lkxyz', k, k)
        eps_k_m = torch.einsum('lkm,mxyz->lkxyz', e3, k)

        coeff1_G1 = (1. / (mu0 * k2)) - (c / (k2 + a ** 2))
        term1_G1  = coeff1_G1.unsqueeze(0).unsqueeze(0) * eye3.view(3, 3, 1, 1, 1)
        coeff2_G1 = (d / (k2 ** 2)) - (g / k2) + (g / (k2 + a ** 2))
        term2_G1  = coeff2_G1.unsqueeze(0).unsqueeze(0) * k_lk
        G1_lk     = term1_G1 - term2_G1

        coeff_G2H1 = (1j / (2. * mu0)) * (1. / k2 - 1. / (k2 + a ** 2))
        G2_lk     = coeff_G2H1.unsqueeze(0).unsqueeze(0) * eps_k_m
        H1_lk     = G2_lk.clone()

        coeff1_H2 = (1. / gamma0) * (1. / (k2 + a ** 2))
        term1_H2  = coeff1_H2.unsqueeze(0).unsqueeze(0) * eye3.view(3, 3, 1, 1, 1)
        coeff2_H2 = (h / (k2 + a ** 2)) - (r / (k2 + b ** 2)) - (1. / (4. * mu0 * k2))
        term2_H2  = coeff2_H2.unsqueeze(0).unsqueeze(0) * k_lk
        H2_lk     = term1_H2 + term2_H2

        # zero-frequency regularisation
        G1_lk[..., zero_freq_mask] = 0.
        G2_lk[..., zero_freq_mask] = 0.
        H1_lk[..., zero_freq_mask] = 0.
        H2_lk[..., zero_freq_mask] = 0.

        print("Intermediate tensors G_lk, H_lk completed.")

        # -- final Greens operators Γ, Λ ------------------------------------
        k_c  = k.to(torch.complex128)
        e3_c = e3.to(torch.complex128)
        G1_c = G1_lk.to(torch.complex128)
        H2_c = H2_lk.to(torch.complex128)

        Gamma1 = (-torch.einsum('kxyz,mxyz,lnxyz->klmnxyz', k_c, k_c, G1_c)
                  - 1j * torch.einsum('mxyz,lkr,rnxyz->klmnxyz', k_c, e3_c, H1_lk))
        Gamma2 = (-torch.einsum('kxyz,mxyz,lnxyz->klmnxyz', k_c, k_c, G2_lk)
                  - 1j * torch.einsum('mxyz,lkr,rnxyz->klmnxyz', k_c, e3_c, H2_c))
        Gamma3 = -torch.einsum('lxyz,mxyz,knxyz->klmnxyz', k_c, k_c, H1_lk)
        Gamma4 = -torch.einsum('lxyz,mxyz,knxyz->klmnxyz', k_c, k_c, H2_c)
        Lambda1 = (-1j * torch.einsum('kxyz,lrxyz,rmn->klmnxyz', k_c, G2_lk, e3_c)
                   + torch.einsum('lkr,rpxyz,pmn->klmnxyz', e3_c, H2_c, e3_c))
        Lambda2 = -1j * torch.einsum('lxyz,kpxyz,pmn->klmnxyz', k_c, H2_c, e3_c)

        print("Greens operators Γ, Λ completed.")
        print("=" * 60)

        return {
            'Gamma1': Gamma1, 'Gamma2': Gamma2, 'Gamma3': Gamma3,
            'Gamma4': Gamma4, 'Lambda1': Lambda1, 'Lambda2': Lambda2,
        }

    def build_reference_greens(self):
        """Greens tensor for the arithmetic-mean reference medium."""
        return self.get_greens_tensor(
            lambda0=self.lambda0, mu0=self.mu0, kappa0=self.mu_c0,
            alpha0=self.l0, beta0=self.h0 - self.hc0, gamma0=self.h0 + self.hc0,
        )
