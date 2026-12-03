# HPC Build & Job Scripts

Store SLURM submission scripts, module-load environments, and solver build/scaling notes here (e.g., MFC 5.0 CPU/GPU build scripts, weak/strong scaling logs, and checkpoint/restart utilities).

> **Note:** Never commit raw simulation outputs (`.h5`, `.silo`, `.vtk`, `slurm-*.out`); keep them on HPC scratch storage and store only lightweight reduced diagnostics/CSV summaries in `analysis/`.
