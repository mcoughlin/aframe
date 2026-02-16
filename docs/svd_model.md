# BNS Detection with Frequency-Domain SVD Model

This document describes the `SupervisedDecimatedSVDNet` architecture for
binary neutron star (BNS) gravitational wave detection, including data
preparation, SVD basis computation, training, and lessons learned.

**Status:** Work in progress. The shallow architecture with LayerNorm
achieves AUROC > 0.52 at `max_fpr=1e-3` after ~15 epochs and is
actively training toward convergence (300 epochs, early stopping).

## Overview

The SVD model uses frequency-domain SVD compression for multi-rate decimated
detection. Long BNS
signals (64 s kernel) are split into decimation branches at different sample
rates. Each branch:

1. FFTs its time-domain segment to the frequency domain.
2. Projects onto a reduced SVD basis (linear layer initialized with the
   precomputed V matrix), filtering out noise components orthogonal to the
   signal manifold.
3. Processes the resulting SVD coefficients through a dense network.

Branch embeddings are concatenated and passed to a linear classifier that
outputs a detection statistic.

**Why frequency domain?** BNS waveforms have rapidly varying phase in the time
domain, requiring many SVD components to capture the signal manifold. In the
frequency domain the amplitude envelope varies smoothly with mass, so far fewer
components are needed (~100-400 vs thousands).

## New Components

This PR adds the following to aframe:

| File | What |
|------|------|
| `libs/architectures/architectures/supervised.py` | `SupervisedDecimatedSVDNet`, `SupervisedDecimatedResNet`, `FreqDomainSVDProjection`, `DenseResidualBlock` |
| `projects/train/train/model/supervised.py` | `SupervisedDecimatedAframe` Lightning module for multi-branch architectures |
| `projects/train/train/data/supervised/time_frequency_domain.py` | `DecimatedTimeDomainSupervisedAframeDataset` — whiten + decimate data loader |
| `projects/train/train/callbacks.py` | `SVDUnfreezeCallback` for automatic two-phase training |
| `projects/train/train/data/base.py` | `val_snr` parameter for validation signal rescaling |
| `scripts/compute_svd_basis.py` | Compute frequency-domain SVD bases from waveforms |
| `scripts/generate_bns_waveforms.py` | Generate BNS waveforms with TaylorF2 |
| `scripts/generate_val_waveforms.py` | Generate validation waveform sets |
| `scripts/compute_asd.py` | Measure ASD from background data |
| `scripts/fetch_background.py` | Download LIGO strain data from GWOSC |
| `projects/train/configs/bns_svd_v3.yaml` | Current best training config |

## Architecture

### `FreqDomainSVDProjection`

Each projection layer:

1. Takes time-domain input of shape `(batch, num_ifos, n_samples)`.
2. Applies `torch.fft.rfft` per IFO to get complex frequency series.
3. Stacks real and imaginary parts: `(batch, num_ifos, 2 * n_freq)`.
4. Projects via a linear layer initialized with V^T from the SVD.
5. Flattens to `(batch, num_ifos * n_svd)`.

Supports **per-IFO projections** (`per_ifo=True`): separate learned
weights per interferometer, all initialized from the same V matrix but
free to diverge during Phase 2 fine-tuning.

### `SupervisedDecimatedSVDNet`

Three dense network modes, controlled by `branch_hidden_dims`:

| Mode | `branch_hidden_dims` | Description |
|------|---------------------|-------------|
| **Shallow** | `"shallow"` | `Linear → ReLU → Dropout → Linear` per branch. ~368K trainable params total. Currently the best-performing option. |
| **Flat** | `None` (uses `branch_hidden_dim`) | Fixed-width residual blocks. Legacy mode. |
| **Tapering** | `[512, 256, 128]` | Tapering width stages with `num_blocks_per_stage` residual blocks at each width. ~7.6M params. Has not yet converged successfully. |

### Normalization: LayerNorm, not BatchNorm

**Critical finding:** `BatchNorm1d` causes a train/eval discrepancy where the
model exploits batch-level statistics during training. In eval mode, the fixed
running statistics produce near-constant output (std ~0.05 vs ~0.8 in train),
collapsing AUROC to 0.5. All normalization uses `LayerNorm`:

- `normalize_svd: true` applies `LayerNorm` to SVD coefficient output
- `norm_type: "layer"` in `DenseResidualBlock` (only used for tapering/flat modes)

### Current best config (`bns_svd_v3.yaml`)

| Parameter | Value | Notes |
|-----------|-------|-------|
| `branch_hidden_dims` | `shallow` | Minimal dense network |
| `n_svd` | `[400, 400, 200, 350]` | SVD components per branch |
| `per_ifo_svd` | `true` | Separate projection per IFO |
| `normalize_svd` | `true` | LayerNorm on SVD output |
| `freeze_svd` | `true` | Frozen during Phase 1 |
| `batch_size` | 256 | |
| `waveform_prob` | 0.5 | 50% of batch contains signals |
| `learning_rate` | 1e-3 | With OneCycleLR |
| SNR range | 30-100 | PowerLaw(-3) distribution |
| `val_snr` | 30 | Minimum validation SNR |

## End-to-End Pipeline

```
1. Generate waveforms  ──>  2. Fetch background  ──>  3. Compute SVD bases  ──>  4. Train
```

All scripts live under `scripts/` and configs under
`projects/train/configs/`.

---

### Step 1: Generate BNS Waveforms

```bash
# Training set (2000 waveforms)
python scripts/generate_bns_waveforms.py \
    --output /path/to/data/bns/train_waveforms.h5 \
    --num-waveforms 2000 \
    --sample-rate 2048 \
    --duration 90.0

# Validation set (500 waveforms)
python scripts/generate_val_waveforms.py \
    --output /path/to/data/bns/val_waveforms.h5 \
    --num-waveforms 500 \
    --sample-rate 2048 \
    --duration 90.0
```

### Step 2: Fetch Background Data

```bash
python scripts/fetch_background.py \
    --output-dir /path/to/data/bns \
    --num-segments 16 \
    --sample-rate 2048 \
    --ifos H1 L1
```

### Step 3: Compute SVD Bases

```bash
python scripts/compute_svd_basis.py \
    --waveforms /path/to/data/bns/train_waveforms.h5 \
    --output /path/to/data/bns/svd_bases.h5 \
    --schedule "[[0,32,128],[32,56,256],[56,60,512],[60,64,2048]]" \
    --n-svd 400 \
    --kernel-length 64 \
    --sample-rate 2048
```

For each branch defined in the decimation schedule, the script:

1. Extracts the relevant time segment from each waveform (both
   polarizations, doubling the effective training set).
2. Decimates to the branch's target sample rate.
3. FFTs to frequency domain.
4. Stacks real + imaginary parts into a real-valued matrix.
5. Computes truncated SVD to get the top `n_svd` right singular vectors.
6. Saves the V matrix per branch.

#### Decimation schedule

```
[[0, 32, 128], [32, 56, 256], [56, 60, 512], [60, 64, 2048]]
```

| Branch | Time range | Sample rate | Duration | Freq bins |
|--------|-----------|-------------|----------|-----------|
| 0 | 0-32 s | 128 Hz | 32 s | 2049 |
| 1 | 32-56 s | 256 Hz | 24 s | 3073 |
| 2 | 56-60 s | 512 Hz | 4 s | 1025 |
| 3 | 60-64 s | 2048 Hz | 4 s | 4097 |

The schedule must match between SVD computation, config, and data loader.

### Step 4: Train

```bash
cd projects/train
python -m train fit --config configs/bns_svd_v3.yaml
```

Or via SLURM:

```bash
sbatch scripts/slurm_svd_v3_train.sh
```

## Two-Phase Training

### `SVDUnfreezeCallback`

The `SVDUnfreezeCallback` automates the two-phase strategy:

- **Phase 1** (epochs 0 to `unfreeze_epoch`): SVD projections are frozen.
  Only the dense branches and classifier train.
- **Phase 2** (epoch `unfreeze_epoch` onward): SVD layers are unfrozen and
  added to the optimizer with learning rate scaled by `svd_lr_factor`.

```yaml
callbacks:
  - class_path: train.callbacks.SVDUnfreezeCallback
    init_args:
      unfreeze_epoch: 200
      svd_lr_factor: 0.01
```

No manual checkpoint swapping needed — the callback handles the transition
mid-training.

## Validation Signal Rescaling (`val_snr`)

Validation waveforms are generated at astrophysical distances without
reference to a specific PSD. When injected into real background, the
effective whitened SNR can be much lower than expected (e.g., whitened
SNR of 3-7 for signals that appear to be SNR 50-100 at generation time).

The `val_snr` parameter in the data config rescales validation signals
so their network SNR (computed against the actual validation background
PSD) is at least the specified value. Signals already above the threshold
keep their natural amplitude. This makes AUROC a meaningful measure of
the model's discrimination ability.

```yaml
data:
  init_args:
    val_snr: 30   # minimum validation SNR, matching training range
```

## Lessons Learned

### BatchNorm causes train/eval collapse

Using `BatchNorm1d` anywhere in the SVD network (either as
`normalize_svd` on SVD output or `norm_type: "batch"` in
`DenseResidualBlock`) causes the model to learn batch-level statistics
during training. In eval mode, the frozen running mean/variance produce
a near-constant output regardless of input, giving AUROC = 0.4997 for
every epoch. Diagnosis: train-mode output std ~0.8, eval-mode std ~0.05
(a 14x ratio). **Fix: use LayerNorm everywhere.**

### Shallow networks outperform deep ones (so far)

The deep tapering network (7.6M params, `[512, 256, 128]` with 2 blocks
per stage) has not yet converged — AUROC stays at ~0.5 after 28 epochs
even with LayerNorm. The shallow network (368K params, single hidden
layer per branch) reaches AUROC 0.52+ within 15 epochs. This may be due
to the signal regime (low effective SNR) where a simpler model
generalizes better from limited gradient signal.

### Validation SNR mismatch

Validation waveforms generated without a reference PSD have
unpredictable effective SNRs when injected into real background. Most
"bright" validation signals (stored SNR 50-100) turn out to have
whitened SNR 3-7 — barely detectable. The `val_snr` parameter fixes
this by rescaling at injection time using the actual background PSD.

### Planned improvements

1. **Whitened SVD bases** — whiten waveforms with the measured O3 ASD
   before computing the SVD, focusing the basis on the detector's
   sensitive band.
2. **More training waveforms for SVD** — increase from 2,000 to
   10,000-50,000 for better parameter space coverage.
3. **Deeper networks** — investigate why the tapering architecture fails
   and whether an intermediate depth (e.g., 3-4 stages) works.
