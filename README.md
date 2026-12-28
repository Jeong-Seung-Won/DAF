# DAF: Decomposed Attention Frequency Debiased Transformer

Official implementation of our CIKM 2026 paper:

> Kangjun Lee\*, SeungWon Jeong\*, JongU Park, Youjin Shin, and Simon S. Woo. (\*equal contribution)
> **Decomposed Attention Frequency Debiased Transformer Model: Large Time-series Model for Satellite Orbit Prediction.** CIKM 2026.
> [doi:10.1145/3799682.3841060](https://doi.org/10.1145/3799682.3841060)

DAF is pre-trained on Starlink orbits and predicts the orbits of other satellites zero-shot, without training on them. From 512 minutes of position and velocity it forecasts the next 90 minutes. It builds on FredFormer with three changes:

- **RFFT and inverse RFFT** replace the full Fourier transform, because orbit data are real-valued.
- **A learnable positional embedding** replaces patching, and layer normalization is removed.
- **Tensorized Multi-Head Attention** stores the query, key and value weights as Tensor Train cores.

<div align="center">
<img src="DAF%20Architecture.png" width="1000" alt="Dataset collection, DAF architecture and evaluation">
</div>

## Results

All numbers are from the paper, on z-score normalized data. The model is trained on 6,955 Starlink satellites and compared with 16 baselines.

**Starlink test set** (mean ± standard deviation of three runs)

| Model | MSE | MAE | Parameters |
|---|---:|---:|---:|
| TimesFM (best baseline) | 0.001506 ± 0.000157 | 0.028408 ± 0.001259 | 498,828,960 |
| CycleNet | 0.002084 ± 0.000003 | 0.034367 ± 0.000026 | 46,710 |
| FredFormer (backbone) | 0.034392 ± 0.002362 | 0.163769 ± 0.005493 | 290,194 |
| **DAF** | **0.000981 ± 0.000030** | **0.023853 ± 0.000072** | 224,556 |

**Zero-shot MSE on other satellites**

| Dataset | Best baseline | DAF | Improvement |
|---|---:|---:|---:|
| ASTROCAST | 0.000357 (CycleNet) | **0.000302** | 15.41% |
| CAPELLA | 0.004105 (GRU) | **0.002860** | 30.33% |
| ICEYE | 0.002334 (CycleNet) | **0.001004** | 56.98% |
| KINEIS | 0.010210 (GRU) | **0.009251** | 9.39% |
| KUIPER | **0.000444** (CycleNet) | 0.000474 | -6.76% |
| LEMUR | 0.002139 (CycleNet) | **0.000942** | 55.96% |
| SKYSAT | 0.000948 (CycleNet) | **0.000628** | 33.76% |
| KOMPSAT-3 | **0.014227** (GRU) | 0.014248 | -0.15% |
| KOMPSAT-3A | 0.001129 (TimesFM) | **0.000738** | 34.63% |
| KOMPSAT-5 | 0.001127 (TimesFM) | **0.001042** | 7.54% |

DAF has the lowest MSE on 8 of these 10 datasets. MAE for every model is in Tables 4 and 5 of the paper.

## Quick start

```bash
pip install -r requirements.txt
```

`requirements.txt` pins PyTorch 2.6.0. For a specific CUDA version, install PyTorch first by following [pytorch.org](https://pytorch.org/get-started/locally/).

To check the pipeline without real data, generate synthetic circular orbits, then train and evaluate on them. This runs on a CPU and does not reproduce the paper's results.

```bash
python examples/make_demo_data.py
DAF_DATA_DIR=data/demo python main.py --seed 1
DAF_DATA_DIR=data/demo python inference.py --base_dir data/demo --seeds 1
```

## Data preparation

The orbit data are not included. To rebuild them:

1. Download TLE histories from [Space-Track](https://www.space-track.org/): Starlink for training, and ASTROCAST, CAPELLA, ICEYE, KINEIS, KUIPER, LEMUR and SKYSAT for zero-shot evaluation.
2. Propagate them to one-minute states with [Orekit](https://www.orekit.org/).
3. Save each satellite as a `.pt` tensor of shape `(T, 6)` with columns `x, y, z, vx, vy, vz`.
4. Create the index files below.

```text
data/
├── train.csv        # column file_path: one .pt file per row
├── val.csv
├── test.csv
├── stats.pkl        # {"means": [6 values], "stds": [6 values]} from the training split
└── ICEYE_pt.csv     # columns file_path and, optionally, file_id; one CSV per constellation
```

The code reads `data/` by default. Set `DAF_DATA_DIR` to use another folder.

## Training

```bash
python main.py --seed 1
```

This saves the checkpoint with the lowest validation loss as `best_ours_tt(1).pt` and reports the Starlink test error. The paper averages three runs. To choose a GPU, set `CUDA_VISIBLE_DEVICES`.

## Zero-shot evaluation

```bash
python inference.py --base_dir data --seeds 1 2 3
```

This loads one checkpoint per seed and writes a CSV per constellation to `eval_results_norm/`. Constellations without an index file are skipped.

The batch size must be a multiple of the TT rank (32 by default), because the tensorized attention arranges the batch in groups of that size. The default is 512, and incomplete batches are dropped, so a satellite with fewer than 512 windows gives `nan`.

## Files

| File | Content |
|---|---|
| `DAF.py` | The model |
| `config.py` | Model settings used in the paper (224,556 parameters) |
| `utils.py` | Data loading, normalization, and training and evaluation loops |
| `main.py` | Training on Starlink |
| `inference.py` | Zero-shot evaluation per constellation |
| `examples/make_demo_data.py` | Synthetic data for checking the pipeline |

## Citation

```bibtex
@inproceedings{lee2026daf,
  title     = {Decomposed Attention Frequency Debiased Transformer Model: Large Time-series Model for Satellite Orbit Prediction},
  author    = {Lee, Kangjun and Jeong, SeungWon and Park, JongU and Shin, Youjin and Woo, Simon S.},
  booktitle = {Proceedings of the 35th ACM International Conference on Information and Knowledge Management (CIKM '26)},
  year      = {2026},
  doi       = {10.1145/3799682.3841060}
}
```
