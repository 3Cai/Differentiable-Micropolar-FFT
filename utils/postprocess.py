"""
Post-processing and publication-quality visualisation for micropolar FFT results.

Supports paper-style multi-panel tensor-field plots (stress, strain, curvature,
couple stress, plastic strain) with local zoom, grouped colourbars, and
Times New Roman / Computer Modern typography.
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FormatStrFormatter


class PostProcessor:
    """Static methods for plotting 2D slices of 3D/pseudo-3D tensor fields."""

    @staticmethod
    def plot_phase_distribution(save_dir: str, phase, N: int, L: float = 2.0):
        """Plot and save the material-phase distribution (zoom on inclusion)."""
        if isinstance(phase, torch.Tensor):
            c = (phase.shape[-1] - 1) // 2 if phase.shape[-1] > 1 else 0
            phase_data = phase.detach().cpu().numpy()[:, :, c]
        else:
            c = (phase.shape[-1] - 1) // 2 if phase.shape[-1] > 1 else 0
            phase_data = phase[:, :, c]

        x = np.linspace(0, L, N)
        y = np.linspace(0, L, N)
        X, Y = np.meshgrid(x, y, indexing='ij')

        fig, ax = plt.subplots(1, 1, figsize=(8, 8), constrained_layout=True)
        plt.rcParams.update({'font.size': 12, 'font.family': 'serif',
                             'mathtext.fontset': 'cm'})

        im = ax.pcolormesh(X, Y, phase_data, cmap='coolwarm', shading='gouraud')
        ax.set_xlim(0.925, 1.075)
        ax.set_ylim(0.925, 1.075)
        ax.set_aspect('equal')
        ax.set_title('Material Phase Distribution', fontsize=16, pad=10)
        ax.set_xlabel('$x_1$', fontsize=14)
        ax.set_ylabel('$x_2$', fontsize=14)

        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=10)
        cbar.set_label('Phase (0=matrix, 1=inclusion)', fontsize=12)

        save_path = f"{save_dir}_phase_distribution_zoom.png"
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.',
                    exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[Phase Distribution] saved to: {save_path}")
        plt.close()

    @staticmethod
    def plot_paper_style_general(
        save_dir: str, field1, field2, phase, N: int, L: float = 2.0,
        sym1: str = 't', sym2: str = 'm', filename_tag: str = 'stress',
    ):
        """Paper-style 2×3 panel: field1 (left 2 cols) + field2 (right col)
        with grouped colourbars and zoom on the inclusion.

        field1, field2: tensors of shape (3, 3, N, N, Nz) or (3, 3, N, N).
        """
        plt.rcParams.update({
            'font.family': 'Times New Roman',
            'mathtext.fontset': 'cm',
        })

        # -- extract slice ---------------------------------------------------
        def _extract(f):
            if isinstance(f, torch.Tensor):
                c = (f.shape[-1] - 1) // 2 if f.shape[-1] > 1 else 0
                return f.detach().cpu().numpy()[:, :, :, :, c]
            c = (f.shape[-1] - 1) // 2 if f.shape[-1] > 1 else 0
            return f[:, :, :, :, c]

        d1 = _extract(field1)
        d2 = _extract(field2)

        x = np.linspace(0, L, N)
        y = np.linspace(0, L, N)
        X, Y = np.meshgrid(x, y, indexing='ij')

        center = L / 2.
        zoom_radius = 0.075
        xlims = [center - zoom_radius, center + zoom_radius]
        ylims = [center - zoom_radius, center + zoom_radius]

        # zoom-based colour range
        mask_zoom = (np.abs(X - center) < zoom_radius) & (np.abs(Y - center) < zoom_radius)
        g1_vals = np.concatenate([d1[0, 0][mask_zoom], d1[1, 0][mask_zoom],
                                  d1[0, 1][mask_zoom], d1[1, 1][mask_zoom]])
        g2_vals = np.concatenate([d2[2, 0][mask_zoom], d2[2, 1][mask_zoom]])
        vmin1, vmax1 = g1_vals.min(), g1_vals.max()
        vmin2, vmax2 = g2_vals.min(), g2_vals.max()

        print(f"[{filename_tag}] Stress Range: [{vmin1:.4f}, {vmax1:.4f}]")
        print(f"[{filename_tag}] Couple Range: [{vmin2:.4e}, {vmax2:.4e}]")

        # -- layout via GridSpec ---------------------------------------------
        fig = plt.figure(figsize=(16, 9))
        gs = gridspec.GridSpec(2, 4, width_ratios=[1, 1, 0.25, 1],
                               wspace=0.15, hspace=0.25)
        axes = np.empty((2, 3), dtype=object)
        axes[0, 0] = fig.add_subplot(gs[0, 0])
        axes[0, 1] = fig.add_subplot(gs[0, 1])
        axes[1, 0] = fig.add_subplot(gs[1, 0])
        axes[1, 1] = fig.add_subplot(gs[1, 1])
        axes[0, 2] = fig.add_subplot(gs[0, 3])
        axes[1, 2] = fig.add_subplot(gs[1, 3])
        plt.subplots_adjust(right=0.92, left=0.08)

        # panel layout
        plot_config = [
            (d1, [0, 0], f'${sym1}_{{11}}(x_1, x_2)$', axes[0, 0], 1),
            (d1, [1, 0], f'${sym1}_{{12}}(x_1, x_2)$', axes[0, 1], 1),
            (d2, [2, 0], f'${sym2}_{{13}}(x_1, x_2)$', axes[0, 2], 2),
            (d1, [0, 1], f'${sym1}_{{21}}(x_1, x_2)$', axes[1, 0], 1),
            (d1, [1, 1], f'${sym1}_{{22}}(x_1, x_2)$', axes[1, 1], 1),
            (d2, [2, 1], f'${sym2}_{{23}}(x_1, x_2)$', axes[1, 2], 2),
        ]

        colormap = 'plasma'
        im_g1 = None
        im_g2 = None
        ticks = [center - 0.05, center, center + 0.05]

        for data_src, idxs, title, ax, gid in plot_config:
            i, j = idxs
            field = data_src[i, j]
            vmin, vmax = (vmin1, vmax1) if gid == 1 else (vmin2, vmax2)
            im = ax.pcolormesh(X, Y, field, cmap=colormap, shading='gouraud',
                               vmin=vmin, vmax=vmax)
            if gid == 1:
                im_g1 = im
            else:
                im_g2 = im
            ax.set_xlim(xlims)
            ax.set_ylim(ylims)
            ax.set_aspect('equal')
            ax.set_title(title, fontsize=18)
            ax.tick_params(axis='both', which='major', labelsize=16)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)

        axes[1, 0].set_xlabel('$x_1$', fontsize=18)
        axes[1, 1].set_xlabel('$x_1$', fontsize=18)
        axes[1, 2].set_xlabel('$x_1$', fontsize=18)
        axes[0, 0].set_ylabel('$x_2$', fontsize=18)
        axes[1, 0].set_ylabel('$x_2$', fontsize=18)
        axes[0, 2].set_ylabel('$x_2$', fontsize=18)
        axes[1, 2].set_ylabel('$x_2$', fontsize=18)

        # grouped colourbars
        cbar1 = fig.colorbar(im_g1, ax=axes[:, :2].ravel().tolist(),
                             fraction=0.05, pad=0.02, aspect=30)
        cbar1.ax.tick_params(labelsize=16)
        cbar2 = fig.colorbar(im_g2, ax=axes[:, 2].ravel().tolist(),
                             fraction=0.1, pad=0.04, aspect=30)
        cbar2.ax.tick_params(labelsize=16)
        cbar2.ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

        filename = f"{filename_tag}_Paper_Style.png"
        save_path = f"{save_dir}_{filename}"
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.',
                    exist_ok=True)
        # plt.savefig(save_path, dpi=300, bbox_inches='tight')
        # print(f"[{filename_tag}] saved to: {save_path}")
        plt.show()
        plt.close()

    @staticmethod
    def post_process_results(
        save_dir: str, phase, N: int,
        t_i, m_i, e_i, g_i,
        e_p_i=None, g_p_i=None, ep_i=None,
        L: float = 2.0,
    ):
        """Run the full post-processing pipeline.

        Generates stress, strain, and (optionally) plastic-strain panels.
        """
        PostProcessor.plot_paper_style_general(
            save_dir, t_i, m_i, phase, N, L, 't', 'm', 'Stress')

        PostProcessor.plot_paper_style_general(
            save_dir, e_i, g_i, phase, N, L,
            r'\varepsilon', r'\kappa', 'Strain')

        if e_p_i is not None:
            PostProcessor.plot_paper_style_general(
                save_dir, e_p_i, g_p_i, phase, N, L,
                r'\varepsilon^p', r'\kappa^p', 'Plastic_Strain')

        print(f"Post-processing complete. Outputs in {save_dir}")
