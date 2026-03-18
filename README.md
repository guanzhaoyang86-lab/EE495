# SP-PR-NODE for Van der Pol Dynamics

A reproducible implementation of a **Structure-Preserving, Parameterized Neural ODE** with **Poincare return regularization** for learning families of Van der Pol systems.

---

## Overview

This repository implements a lightweight Scientific Machine Learning pipeline for the **Van der Pol oscillator**. The project is designed around three ideas:

1. **Parameterized dynamics learning**: one model learns a family of systems across different values of the physical parameter `mu`.
2. **Structure preservation**: the model does **not** learn a fully black-box vector field; it preserves known system structure.
3. **Poincare return regularization**: training includes a geometric constraint based on section-crossing events, so the model is encouraged to preserve long-term oscillatory behavior rather than only short-horizon trajectory fit.

This repository is focused on:
- clear method implementation,
- config-driven experiments,
- reproducibility,
- and easy comparison of Poincare loss formulations.

---

## What This Repository Implements

This project targets the Van der Pol system:

```text
x'' - mu (1 - x^2) x' + x = 0,   mu > 0
```

Converted to first-order form with state `z = [x, y]`:

```text
dx/dt = y
dy/dt = mu (1 - x^2) y - x
```

The model is **not** a fully black-box vector field. It preserves known structure:

```text
dx/dt = y
dy/dt = -x + mu * y * psi_theta(x, y, mu_norm)
```

where:

- `psi_theta` is a small MLP,
- `mu_norm` is normalized by training-set statistics.

---

## Why This Method

For oscillatory dynamical systems, low short-term trajectory error does **not** necessarily imply correct long-term behavior. A model may fit trajectories locally but still produce:

- phase drift,
- amplitude distortion,
- or an incorrect limit-cycle geometry.

The Van der Pol system is a useful benchmark because its dynamics are nonlinear and converge to a stable limit cycle. Therefore, this project does not only optimize pointwise prediction; it also introduces a Poincare return loss to constrain the learned dynamics at the level of periodic geometry.

---

## Math Development

### 1. Ground-Truth Dynamical System

The Van der Pol equation is

```text
x'' - mu (1 - x^2) x' + x = 0
```

and in first-order form:

```text
dx/dt = y
dy/dt = mu (1 - x^2) y - x
```

Equivalently, the true vector field is

```text
f_mu(x, y) = [ y,
               mu (1 - x^2) y - x ].
```

### 2. Structure-Preserving Parameterization

A plain Neural ODE baseline would learn

```text
(dx/dt, dy/dt) = MLP(x, y, mu),
```

which is fully black-box.

Instead, this repository uses a structure-preserving parameterization:

```text
dx/dt = y
dy/dt = -x + mu * y * psi_theta(x, y, mu_norm)
```

This design is motivated by the analytical form of the true system:

```text
mu (1 - x^2) y - x = -x + mu * y * (1 - x^2).
```

So the known structure is retained, and only the nonlinear damping component is learned through `psi_theta`.

### 3. Joint Training Objective

Training uses three loss terms:

```text
L = lambda_traj * L_traj + lambda_vf * L_vf + lambda_pr * L_pr
```

#### a) Trajectory loss

```text
L_traj = MSE(predicted trajectory, true trajectory)
```

This encourages rollout accuracy in state space.

#### b) Vector-field loss

```text
L_vf = MSE(predicted vector field, ground-truth Van der Pol derivatives)
```

Because the data are generated from the known Van der Pol equation, exact derivatives are available. This term helps ensure that the model learns the local dynamics, not only integrated trajectory agreement.

#### c) Poincare return loss

A section crossing is defined when:

- `x` crosses from negative to non-negative,
- and `y > 0`.

For matched crossing event `k`, let:

- `T_k` be the crossing time,
- `R_k` be the return value,
- `T_hat_k`, `R_hat_k` be the predicted counterparts.

Then the event-wise discrepancy is:

```text
omega_t * |T_hat_k - T_k| + omega_r * |R_hat_k - R_k|
```

This loss regularizes the model toward correct periodic geometry.

### 4. Poincare Loss Modes

`sp_pr_node.poincare.poincare_loss_batch` supports two aggregation modes:

- `global_k` (default): strict global event averaging

```text
L_pr = (1/K) * sum_k [omega_t * |T_hat_k - T_k| + omega_r * |R_hat_k - R_k|]
```

where `K` is the total number of matched events in the batch.

- `per_traj_mean` (legacy): average per trajectory first, then across trajectories.

Set via:

```text
training.poincare_loss_mode
```

in the config.

---

## Project Layout

```text
.
├── configs/
│   └── default.yaml
├── data/
│   └── processed/
├── sp_pr_node/
│   ├── data.py
│   ├── integrators.py
│   ├── metrics.py
│   ├── model.py
│   ├── poincare.py
│   ├── utils.py
│   └── vdp.py
├── scripts/
│   ├── generate_data.py
│   ├── train.py
│   ├── evaluate.py
│   ├── compare_poincare_loss_modes.py
│   └── run_all.sh
├── tests/
├── requirements-lock.txt
└── requirements.txt
```

---

## Environment Setup

### Option A: `venv`

```bash
python -m venv .venv
. .venv/Scripts/activate        # Windows PowerShell
# source .venv/bin/activate     # Linux/macOS
pip install -r requirements.txt
# Optional: strict pinned install
# pip install -r requirements-lock.txt
```

### Option B: `conda` (example)

```bash
conda create -n spprnode python=3.10 -y
conda activate spprnode
pip install -r requirements.txt
# Optional: strict pinned install
# pip install -r requirements-lock.txt
```

---

## Environment / Reproducibility Checklist

For the coursework version, **CPU is recommended** to avoid CUDA / PyTorch compatibility issues and to keep runs stable across machines.

Recommended reproducibility practice:

### 1. Record Python version

```bash
python --version
```

### 2. Record PyTorch version and CUDA availability

```bash
python -c "import torch; print('torch:', torch.__version__); print('cuda available:', torch.cuda.is_available())"
```

### 3. Record platform info

```bash
python -c "import platform; print(platform.platform())"
```

### 4. Keep the config file fixed

All experiments in this repo are config-driven. To reproduce a result, save:

- the config file used,
- the random seed,
- the checkpoint,
- and the evaluation JSON.
- and the dependency lock file (`requirements-lock.txt`).

### 5. Recommended coursework setting

- `seed: 42`
- `device: cpu`

This is the setting used in the main loss-formulation comparison below.

---

## Data Generation

Generate processed datasets:

```bash
python scripts/generate_data.py
```

Default split configuration:

- Train / Val / Test-In `mu`: `[0.5, 1.0, 1.5, 2.0]`
- Test-OOD `mu`: `[0.75, 1.25, 1.75, 2.5]`
- Time grid: `t_end = 20.0`, `dt = 0.1`

Generated files in `data/processed/`:

- `train.npz`
- `val.npz`
- `test_in.npz`
- `test_ood.npz`
- `meta.json`

NPZ fields:

- `t`: shape `(T,)`
- `z`: shape `(N, T, 2)`
- `dz`: shape `(N, T, 2)`
- `mu`: shape `(N,)`

---

## Training

Run training with the default config:

```bash
python scripts/train.py --config configs/default.yaml
```

Main outputs:

- `checkpoints/best.pt`
- `checkpoints/last.pt`
- `results/train_history.json`

---

## Evaluation

Evaluate the best checkpoint:

```bash
python scripts/evaluate.py --config configs/default.yaml --ckpt checkpoints/best.pt
```

Main outputs:

- `results/eval_metrics.json`
- `results/test_in_examples.png`
- `results/test_ood_examples.png`

Metrics include:

- `traj_mse`
- `traj_rmse`
- `traj_mae`
- `vf_mse`
- `poincare_dt_abs`
- `poincare_dr_abs`
- `poincare_matched_events`

---

## Example Output Figures

The following figures are generated by `scripts/evaluate.py`:

### In-distribution (`test_in`)

![test_in examples](results/test_in_examples.png)

### Out-of-distribution (`test_ood`)

![test_ood examples](results/test_ood_examples.png)

---

## One-Command Reproduction

Linux/macOS:

```bash
bash scripts/run_all.sh
```

Windows PowerShell equivalent:

```powershell
python scripts/generate_data.py
python scripts/train.py --config configs/default.yaml
python scripts/evaluate.py --config configs/default.yaml --ckpt checkpoints/best.pt
```

---

## Compare Poincare Loss Modes

Run side-by-side experiments for legacy vs strict Poincare loss:

```bash
python scripts/compare_poincare_loss_modes.py --config configs/default.yaml --device cpu
```

Useful options:

- `--modes per_traj_mean global_k`
- `--tag your_experiment_name`
- `--out_dir results/poincare_mode_compare`

The script writes:

- per-mode checkpoints and metrics,
- a summary file: `comparison_summary.json`.

---

## Expected Results (Default Coursework Comparison)

The following numbers summarize the completed loss-formulation ablation.

### Experiment name

SP-PR-NODE on Van der Pol dynamics: Poincare loss mode comparison (`per_traj_mean` vs `global_k`).

### Shared settings

- `seed = 42`
- `device = cpu`
- `epochs = 120`
- `batch_size = 20`
- `lr = 1e-3`
- `weight_decay = 1e-6`
- `lambda_traj = 1.0`
- `lambda_vf = 0.2`
- `lambda_pr = 0.1`
- `omega_t = 1.0`
- `omega_r = 1.0`
- `max_events = 8`

### Result summary

| Metric | per_traj_mean | global_k |
|---|---:|---:|
| best_val | 0.3689965904 | 0.3786831126 |
| test_in traj_rmse | 0.5695111380 | 0.5919583041 |
| test_ood traj_rmse | 0.6146986067 | 0.6701406005 |
| test_in vf_mse | 0.3242190182 | 0.3271489143 |
| test_ood vf_mse | 0.4087798893 | 0.4090664685 |
| test_in poincare_dt_abs | 0.2281740159 | 0.2429404259 |
| test_ood poincare_dt_abs | 0.2706920803 | 0.2922649682 |
| test_in poincare_dr_abs | 0.1281107962 | 0.1364556700 |
| test_ood poincare_dr_abs | 0.2197086364 | 0.2385052890 |
| matched events (in / ood) | 69 / 65 | 69 / 65 |

### Observed difference (`global_k - per_traj_mean`)

- `best_val`: `+0.0096865222`
- `test_in_traj_rmse`: `+0.0224471661`
- `test_ood_traj_rmse`: `+0.0554419938`
- `test_in_poincare_dt_abs`: `+0.0147664100`
- `test_ood_poincare_dt_abs`: `+0.0215728879`
- `test_in_poincare_dr_abs`: `+0.0083448738`
- `test_ood_poincare_dr_abs`: `+0.0187966526`

### Interpretation

Under the current hyperparameters, the legacy `per_traj_mean` mode performs better than the stricter `global_k` mode.

This does not necessarily mean the strict formulation is conceptually wrong. A more likely explanation is that the global normalization changes the effective scale of the regularizer, so `lambda_pr`, `omega_t`, and `omega_r` may need to be re-tuned specifically for `global_k`.

For the coursework version of the project, the main takeaway is:

- the method is implemented correctly,
- the full pipeline is reproducible,
- and loss normalization details materially affect both optimization and OOD generalization.

---

## Configuration Guide (`configs/default.yaml`)

- `seed`: random seed
- `data.*_path`: dataset paths
- `model.hidden_dim`, `model.num_layers`: MLP size
- `training.device`: `auto`, `cpu`, or `cuda`
- `training.epochs`, `batch_size`, `lr`, `weight_decay`, `grad_clip`
- `training.lambda_traj`, `lambda_vf`, `lambda_pr`: loss weights
- `training.omega_t`, `omega_r`, `max_events`: Poincare term controls
- `training.poincare_loss_mode`: `global_k` or `per_traj_mean`
- `training.early_stopping_patience`, `min_delta`
- `paths.checkpoint_dir`, `paths.result_dir`

---

## Tests

Run tests with:

```bash
pytest -q
```

Current tests cover:

- RK4 integration sanity
- Poincare event extraction
- Structure-preserving constraint (`dx/dt == y`)
- `global_k` vs `per_traj_mean` loss behavior

These checks support the claim that the repository correctly implements:

- a structure-preserving model,
- a parameterized vector field,
- Poincare event extraction,
- and two valid loss aggregation modes.

---

## Reproducibility Notes

- Default seed is fixed (`seed: 42`).
- Data generation, training, and evaluation are config-driven.
- `scripts/evaluate.py` sets local cache directories (`.cache`, `.mplconfig`) for robust plotting in restricted environments.
- For coursework reproducibility, CPU execution is preferred unless your local CUDA / PyTorch stack is already verified.

To make a result fully reproducible, keep together:

- config file,
- random seed,
- checkpoint file,
- evaluation JSON,
- dependency lock file (`requirements-lock.txt`),
- and comparison summary JSON if running ablations.

---

## Troubleshooting

### CUDA compatibility issue on very new GPUs

If `training.device: auto` selects CUDA but your installed PyTorch build does not support your GPU architecture, training can fail with errors like:

```text
no kernel image is available for execution on the device
```

Fix options:

1. Set `training.device: cpu` in config.
2. Or run compare script with `--device cpu`.
3. Install a PyTorch build that supports your GPU compute capability.

### No Poincare events matched

If trajectories are too short or do not cross the section enough times, matched events can be zero for some samples.

Possible fixes:

- increase simulation horizon,
- tune initial-condition ranges in data generation,
- increase `max_events` if longer trajectories are available.

### Result mismatch across runs

Check the following:

- the same config file is being used,
- the seed is fixed,
- the same device is used (`cpu` vs `cuda` can slightly change numerical behavior),
- the same checkpoint is evaluated,
- local package versions have not changed.

---

## Notes

This repository is focused on method reproducibility and clear experimentation flow.

The current coursework version already satisfies the full implementation pipeline:

- parameterized structure-preserving Neural ODE,
- Poincare return regularization,
- config-driven training/evaluation,
- and reproducible loss-mode comparison.

No license file is currently included in the project root.
