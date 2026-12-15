# JEPGeR

**Joint-Embedding Prediction for 3D Fetal Brain MRI Generation from Radiology Reports**

## Task

JEPGeR generates a 3D fetal brain MR volume from a radiology report. Inputs include the imaging findings and diagnostic impression, gestational age, MRI sequence (TSE or BTFE), and optional left and right lateral ventricular atrial widths in millimeters. The generator starts from Gaussian noise and outputs a NIfTI volume on a 0.8 mm isotropic grid.

## Method

JEPGeR combines a joint-embedding predictive architecture (JEPA) with conditional flow matching. The predicted anatomical features directly modulate the decoder that estimates the latent velocity.

![JEPGeR overview showing joint-embedding prediction and flow matching during training, and report-conditioned MRI synthesis at inference](assets/jepger-method.png)

1. **Encode the report and predict a 3D layout.** A frozen Qwen3-Embedding-4B encodes the full report fields and their clauses. Separate inputs carry gestational age, sequence, and side-specific measurements. A layout head predicts tissue probabilities and places a 3D width field for each ventricle with a specified measurement. Global modulation and clause-level cross-attention inject the report into the generator.
2. **Predict clean anatomical representations.** During training, the student receives a noisy, partially masked MRI latent. Intermediate predictor features are trained to match the representations of an exponential-moving-average teacher that sees the clean latent. SIGReg regularizes these features against collapse.
3. **Estimate velocity and decode the volume.** The intermediate features modulate a multiscale 3D U-Net velocity decoder through feature-wise scale and shift. Tissue layout and width fields supply additional spatial conditioning at finer scales. At inference, a Heun solver integrates the learned flow, and a fetal-MRI-adapted MAISI autoencoder decodes the final latent.

## Repository layout

```text
.
├── src/jepger/
│   ├── model.py                   # JEPGeR architecture and multiscale velocity decoder
│   ├── model_components.py        # Transformer blocks, layout and geometry
│   ├── training.py                # Joint training objective and teacher update
│   ├── report.py                  # Report conditions and left/right measurements
│   ├── report_parser.py           # Anatomy and measurements from report text
│   ├── strip_ventricle_metrics.py # Move ventricular widths out of the text condition
│   ├── text_encoder.py            # Qwen3 report embeddings
│   ├── inference.py               # Checkpoint loading and Heun sampling
│   └── codec.py                   # MAISI and tiled volume decoding
├── scripts/generate.py            # Command-line generation
├── configs/                       # MAISI architecture and the output grid
├── assets/jepger-method.png       # Training and inference overview
├── examples/synthetic_report.json # Synthetic input report
├── weights/                       # Checkpoint checksums and local weight location
├── tests/                         # Report-cleaning tests
└── requirements.txt               # Runtime dependencies
```

## Usage

### 1. Set up the environment and weights

Use Python 3.11 and an NVIDIA GPU with BF16 support. Run the following commands from the repository root. The commands use the CUDA 12.6 PyTorch build and fetch the Qwen text encoder at the revision used in the experiments. [PyTorch installation reference](https://pytorch.org/get-started/previous-versions/#v291)

Download both checkpoints from release `v0.1.0` and save them in `weights/`.

- [JEPGeR 100,000-step EMA checkpoint](https://github.com/liyijin6815/JEPGeR/releases/download/v0.1.0/jepger_100k_ema.pt)
- [Fetal MRI–adapted MAISI autoencoder checkpoint](https://github.com/liyijin6815/JEPGeR/releases/download/v0.1.0/maisi_fetal_vae.pt)

The inference script verifies both files against [SHA-256 checksums](weights/SHA256SUMS).

```bash
python3 -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
python3 -m pip install -r requirements.txt
python3 -m pip install -e .
python3 - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    "Qwen/Qwen3-Embedding-4B",
    revision="5cf2132abc99cad020ac570b19d031efec650f2b",
    local_dir="models/Qwen3-Embedding-4B",
)
PY
```

The 100,000-step inference checkpoint includes JEPGeR's EMA generator, latent and age normalization, and the width readout. The second checkpoint contains the frozen, fetal-MRI-adapted MAISI autoencoder. [Pinned Qwen text encoder](https://huggingface.co/Qwen/Qwen3-Embedding-4B/tree/5cf2132abc99cad020ac570b19d031efec650f2b)

### 2. Provide a report

The included [synthetic report](examples/synthetic_report.json) shows the Chinese clinical text format used in training. Set `gestational_age_weeks` in decimal weeks and `sequence` to `TSE` or `BTFE`. `width_mm_left_right` optionally supplies the left and right widths, in that order. Use `null` for an unspecified side. If the field is omitted, the report parser uses recognizable measurements from the report.

### 3. Generate a volume

```bash
python3 scripts/generate.py --report examples/synthetic_report.json --validate-only
python3 scripts/generate.py \
  --report examples/synthetic_report.json \
  --output outputs/example \
  --seed 20261011 --steps 50
```

- `mri.nii.gz` is the generated 3D MR volume.
- `predicted_layout.nii.gz` is the predicted tissue layout. `layout_probabilities.npz` stores its probability maps on the padded generation grid.
- `ventricle_attention.nii.gz` stores the two width-readout attention maps. `result.json` records the seed, generation settings, requested widths, and model width estimates.

## Reproducing the experiments

This repository contains the model, training objective, and inference code. Inference requires the two checkpoints described above. Reproducing training and the paper's cohort-level evaluation requires access to the original image–report pairs and the associated data splits, latent caches, and evaluation inputs. The included example is synthetic.
