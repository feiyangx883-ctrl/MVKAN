# MV-KAN: Multi-View Kolmogorov-Arnold Networks

PyTorch implementation of **MV-KAN** for molecular property prediction.

The model follows the paper's three stages:

1. **Per-view encoding** — atom and optional reduced graphs are encoded by a GNN backbone.
2. **Fourier-KAN Readout (FKR)** — each view's graph embedding is produced by a truncated Fourier series (`--use_kan_readout`).
3. **Fourier-KAN Alignment (FKA)** — view embeddings are projected into a shared space by a gated Fourier-KAN projector (`--align_mode fourier`), optionally refined by cross-view self-attention (`--use_cross_attention`), mean-pooled and passed to an MLP prediction head.

Training optionally adds the pairwise cosine alignment loss from Eq. (28) (`--lambda_align`) and a small Fourier-coefficient regularizer (`--lambda_kan_reg`).

## Environment

Python 3.10 is recommended. Install a CUDA-enabled PyTorch wheel first, then the remaining packages:

```bash
conda create -n mvkan python=3.10 -y
conda activate mvkan
# Example: install the wheel for your CUDA/driver combination from pytorch.org
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

`deepchem` is required by `molgraph/molgraph.py` for atom/bond features and by `molgraph/dataset.py` for the random/scaffold splits. It may pull TensorFlow; if you need a lean environment, pin the DeepChem version that you verify locally and export the resulting environment.

## Data

Two datasets are bundled: `bace` and `bbbp`. The code expects a `dataset/_dataset.csv` row for every dataset key:

```csv
file,smiles,task,splitting,graphtask,class_number
bace,smiles,label,random,classification,1
bbbp,smiles,p_np,scaffold,classification,1
```

To add another MoleculeNet dataset, place `dataset/<name>.csv` in the repository and add a row to `_dataset.csv`. The first run creates validated CSV files, splits, graph caches and substructure vocabularies under `dataset/<name>/` and `vocab/`.

## Quick start

Baseline with concatenated view embeddings and MLP readout:

```bash
python main.py -f bace -m GAT --schema AR \
  --reduced substructure functional \
  --align_mode none --fold 5 --seed 42 --gpu 0
```

MV-KAN (FKR + FKA + cross-view attention + alignment loss):

```bash
python main.py -f bace -m GAT --schema AR \
  --reduced substructure functional \
  --use_kan_readout \
  --align_mode fourier \
  --use_cross_attention \
  --lambda_align 0.1 \
  --kan_grid_size 4 \
  --align_dim 256 --align_heads 4 \
  --fold 5 --seed 42 --gpu 0
```

Useful controlled variants:

```bash
# MLP projector with the same gate/skip/LayerNorm wrapper
python main.py ... --align_mode mlp
# linear projector with the same wrapper
python main.py ... --align_mode linear
# no alignment loss
python main.py ... --lambda_align 0
# CPU smoke test (use bace because it is bundled)
python main.py -f bace -m GAT --schema A \
  --align_mode none --num_epochs 2 --fold 1 --gpu -1
```

`--schema` controls which views are encoded: `A` is atom-only, `R` is reduced-only, and `AR` is atom plus reduced views. `--reduced` accepts `substructure`, `functional`, `junctiontree`, `cluster`, and `pharmacophore`.

`--align_mode fourier` is the proposed FKA projector. `mlp` and `linear` are parameterized controls using the same gating/skip/normalization wrapper. `--align_loss_on` selects whether the cosine loss is applied to the projected tokens or the post-attention refined tokens (default: `refined`).

### Paper-fidelity flags

The implementation keeps paper-faithful defaults:

- Fourier coefficients are fixed-grid harmonics scaled by `--kan_freq_scale` (Eq. 8); `--kan_adaptive_freq` is an optional extension.
- Readout input normalization and residual connections are off by default (`--kan_input_norm`, `--kan_readout_residual` are optional extensions).
- Output normalization after the readout is optional (`--kan_readout_norm`).
- The classification head is the paper's MLP; no extra KAN classifier branch is used.

## Outputs

Each run creates a timestamped directory under `dataset/<dataset>/<model_tag>_.../` with:

- `checkpoints/` — best model per fold and `config.json`;
- `logs/` — per-fold training/validation/test logs;
- `results/` — per-fold results and final mean/std summaries.

The code is single-process per run. On a multi-GPU server assign one job per GPU with `CUDA_VISIBLE_DEVICES` and pass `--gpu 0` (or the appropriate local index). On a laptop use `--gpu -1` for CPU smoke tests and `--gpu 0` when CUDA is available.

## Scope and notes

This repository contains the training/evaluation implementation and the two bundled datasets. It does not include the optional Optuna hyperparameter search, consensus testing, or visualization helpers that were present in the original snapshot; those were removed to keep the training path reproducible and free of heavy optional dependencies. The original paper's full benchmark tables are not stored here and should be regenerated with the code and data versions you use.
