"""
Tensor utility operations for micromorphic FFT-based homogenization.

Provides differentiable double-contraction (ddot42), dyadic product (dyad22),
FFT/iFFT with fftshift, identity-tensor factories, and 4th-order tensor
inversion (Voigt-representation) — all in pytorch for GPU acceleration.

Reference: Moulinec & Suquet (1998), augmented Lagrangian FFT framework.
"""

import torch
import torch.fft

# ---------------------------------------------------------------------------
# Module-level cache for identity tensors (lazily built per device / ndim)
# ---------------------------------------------------------------------------
_TENSOR_CACHE: dict = {}


class TensorUtils:
    """Namespace-like class holding tensor algebra, FFT, and identity helpers."""

    # -- double contractions -------------------------------------------------
    @staticmethod
    def ddot42(A4, B2):
        """A4 : B2  —  double contraction over the last two indices of A4.

        A4 shape … (i, j, k, l, x, y, z) ; B2 shape … (k, l, x, y, z)
        Returns shape … (i, j, x, y, z).
        """
        return torch.einsum('ijklxyz,klxyz->ijxyz', A4, B2)

    @staticmethod
    def dyad22(A2, B2):
        """A2 ⊗ B2  —  dyadic product forming a 4th-order tensor.

        A2, B2 shape … (i, j, x, y, z)
        Returns shape … (i, j, k, l, x, y, z).
        """
        return torch.einsum('ijxyz,klxyz->ijklxyz', A2, B2)

    # -- FFT utilities -------------------------------------------------------
    @staticmethod
    def fft(x: torch.Tensor) -> torch.Tensor:
        """Forward FFT with shifts (real → complex)."""
        return torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(x), dim=(-3, -2)))

    @staticmethod
    def ifft(x: torch.Tensor) -> torch.Tensor:
        """Inverse FFT with shifts (complex → real)."""
        return torch.fft.fftshift(torch.fft.ifftn(torch.fft.ifftshift(x), dim=(-3, -2)))

    # -- identity tensors ----------------------------------------------------
    @staticmethod
    def identity_tensors(ndim: int, N: int, Nz: int, device: torch.device):
        """Build and cache the full suite of identity tensors.

        Returns a dict with keys: I, I4, I4rt, I4s, II, JJ, KK, ones_field.
        """
        cache_key = (ndim, N, Nz, str(device))
        if cache_key in _TENSOR_CACHE:
            return _TENSOR_CACHE[cache_key]

        i_mat = torch.eye(ndim, device=device)
        ones_field = torch.ones(N, N, Nz, device=device)

        I  = torch.einsum('ij,xyz->ijxyz', i_mat, ones_field)
        I4 = torch.einsum('ijkl,xyz->ijklxyz',
                          torch.einsum('il,jk', i_mat, i_mat), ones_field)
        I4rt = torch.einsum('ijkl,xyz->ijklxyz',
                            torch.einsum('ik,jl', i_mat, i_mat), ones_field)
        I4s  = (I4 + I4rt) / 2.

        # volumetric / deviatoric projectors
        II = torch.einsum('ijxyz,klxyz->ijklxyz', I, I)
        JJ = II / 3.
        KK = I4s - JJ

        result = {
            'I': I, 'I4': I4, 'I4rt': I4rt, 'I4s': I4s,
            'II': II, 'JJ': JJ, 'KK': KK, 'ones_field': ones_field,
        }
        _TENSOR_CACHE[cache_key] = result
        return result

    # -- 4th-order tensor inversion (Voigt 9×9) ------------------------------
    @staticmethod
    def invert_tensor_torch(C: torch.Tensor) -> torch.Tensor:
        """Invert a 4th-order tensor field C[i,j,k,l,x,y,z] → C_inv.

        Uses Voigt-index mapping for general 3×3×3×3 (9×9) matrices.
        Handles arbitrary spatial dimensions (2D or 3D).
        """
        *spatial_dims = C.shape[4:]  # e.g. (N, N, Nz)
        N_spatial = 1
        for s in spatial_dims:
            N_spatial *= s

        # Voigt map for unsymmetric 9×9 → (i,j) -> α
        voigt_map = [
            (0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2),
        ]
        C_mat = torch.zeros(9, 9, N_spatial, dtype=C.dtype, device=C.device)

        # Fill
        for a, (i, j) in enumerate(voigt_map):
            for b, (k, l) in enumerate(voigt_map):
                comp = C[i, j, k, l].reshape(N_spatial)
                C_mat[a, b] = comp

        # Permute to (N_spatial, 9, 9) for batched inversion
        C_mat = C_mat.permute(2, 0, 1)
        C_inv = torch.linalg.inv(C_mat)
        C_inv = C_inv.permute(1, 2, 0)  # back to (9, 9, N_spatial)

        # Reshape back to (3, 3, 3, 3, *spatial_dims)
        C_inv_tensor = torch.zeros(3, 3, 3, 3, *spatial_dims,
                                   dtype=C.dtype, device=C.device)
        for a, (i, j) in enumerate(voigt_map):
            for b, (k, l) in enumerate(voigt_map):
                comp = C_inv[a, b].reshape(spatial_dims)
                C_inv_tensor[i, j, k, l] = comp

        return C_inv_tensor

    # -- error computation ---------------------------------------------------
    @staticmethod
    def compute_error(e_i, e_i1, g_i, g_i1, t_i, t_i1, m_i, m_i1) -> float:
        """Relative Frobenius-norm error across strain, curvature, stress, couple."""
        epsilon = 1e-12

        def _err(a_prev, a_curr):
            delta = a_curr - a_prev
            norm_delta = torch.linalg.norm(delta, ord='fro', dim=(0, 1))
            num = torch.mean(norm_delta)
            mean_curr = torch.mean(a_curr, dim=(2, 3, 4))
            den = torch.linalg.norm(mean_curr, ord='fro')
            return num / (den + epsilon)

        errs = torch.stack([_err(e_i, e_i1), _err(g_i, g_i1),
                            _err(t_i, t_i1), _err(m_i, m_i1)])
        max_err = torch.max(errs)
        return float('inf') if torch.isnan(max_err) else max_err.item()
