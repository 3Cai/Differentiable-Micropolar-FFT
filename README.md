# Differentiable Micropolar FFT Homogenisation Engine

**PyTorch-based, fully-tensorised differentiable physics simulation
for micropolar (Cosserat) continuum mechanics using ALM-FFT spectral methods.**

## Core Features

- **Matrix-free spectral solver** — Lippmann-Schwinger equation solved entirely
  in Fourier space via closed-form Greens operators; no stiffness assembly required.
- **End-to-end differentiable** — every iteration of the augmented Lagrangian
  (ALM) loop is traceable by `torch.autograd`, enabling gradient-based
  inverse design and material optimisation.
- **Micropolar elastoplastic constitutive law** — supports Cosserat
  kinematics (independent rotational DoFs), couple stresses, and characteristic
  length scales for size-effect studies.
- **PyVista 3D rendering** — built-in volumetric visualisation of stress,
  strain, curvature, and couple-stress fields.

## Project Structure

```
Differentiable-Micropolar-FFT/
├── core/
│   ├── __init__.py        # package metadata
│   ├── utils.py           # TensorUtils — FFT, einsum, tensor inversion
│   ├── material.py        # MicropolarMaterial — phase, stiffness, Greens
│   └── solver.py          # FFTSolver — basic, ALM, ALM(var), homogenisation
├── utils/
│   ├── __init__.py
│   └── postprocess.py     # PostProcessor — paper-style matplotlib panels
├── examples/
│   └── size_effect_demo.py # single-inclusion benchmark, fully modular
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt
python examples/size_effect_demo.py
```

The demo sets up a two-phase micropolar composite (circular inclusion in a
matrix), runs the basic FFT and ALM solvers, computes the homogenised stiffness
matrix, and optionally generates publication-quality field plots.

## Reference

- Moulinec, H. & Suquet, P. (1998). A numerical method for computing the
  overall response of nonlinear composites with complex microstructure.
  *Computer Methods in Applied Mechanics and Engineering*, 157(1-2), 69–94.
- Michel, J. C., Moulinec, H., & Suquet, P. (2001). A computational scheme
  for linear and non-linear composites with arbitrary phase contrast.
  *International Journal for Numerical Methods in Engineering*, 52(1-2), 139–160.

## License

This project is released for academic use. Contact the author for
commercial licensing.
