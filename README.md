# NexiEmotionNet

**NexiEmotionNet: A Parameter-Efficient Channel-Spatial Attention Convolutional Neural Network for Facial Emotion Recognition**

Mohit Kadwal (Prestige Institute of Engineering Management and Research, Indore, India and Research Scholar at SCSIT, DAVV Indore, India) and Maya Ingle (SCSIT, DAVV Indore, India)

This repository contains the code and result tables for the paper above. NexiEmotionNet stacks four custom
convolution blocks (two 3×3 conv + BatchNorm + ReLU + 2×2 max-pooling each), followed by a simplified CBAM
(average-pool channel attention + 7×7 spatial attention), global average pooling, dropout and a fully connected
classifier. It is trained **from scratch** (random initialization, no pre-trained weights) on the Real-World
Affective Faces Database (RAF-DB) with focal loss, AdamW and a one-cycle learning-rate schedule.

## Main results (RAF-DB test set, 3,068 images, mean ± SD over 5 seeds)

| Metric | Value |
|---|---|
| Accuracy | 78.81 ± 0.77 % |
| Macro-F1 | 69.30 ± 1.07 % |
| Weighted F1 | 78.44 ± 0.81 % |
| Parameters | 1,184,538 (1.185 M) |
| FLOPs (224×224, 2 × MACs) | 5.173 G |
| GPU latency (Colab Tesla T4, batch 1, FP32) | 2.27 ± 0.35 ms |
| CPU latency (Colab Xeon 2 vCPU, 4 threads) | 101.9 ± 7.3 ms |

## Comparison under the identical training pipeline

ResNet-18, MobileNetV2 and EfficientNet-B0 (torchvision implementations, seven output classes) were trained from
scratch with the same data, augmentation, loss, optimizer, scheduler, batch size, epochs and seeds as
NexiEmotionNet (RAF-DB, seeds 0–4).

| Model | Accuracy (%) | Params (M) | GFLOPs | GPU latency (ms) | CPU latency (ms) | ES |
|---|---|---|---|---|---|---|
| NexiEmotionNet | 78.81 ± 0.77 | 1.185 | 5.173 | 2.27 ± 0.35 | 101.9 ± 7.3 | 29.31 |
| ResNet-18 | 83.42 ± 0.58 | 11.18 | 3.627 | 3.07 ± 0.47 | 77.6 ± 9.5 | 2.43 |
| MobileNetV2 | 80.95 ± 0.36 | 2.233 | 0.599 | 5.86 ± 0.32 | 57.2 ± 3.5 | 6.18 |
| EfficientNet-B0 | 78.40 ± 0.49 | 4.017 | 0.769 | 10.37 ± 1.29 | 77.4 ± 4.1 | 1.88 |

ES (efficiency score) = Acc / (P × T), where Acc is the mean test accuracy (%), P the number of trainable
parameters (millions) and T the single-image GPU latency (ms).

**Notes**

- Accuracy: mean ± SD over five runs, trained on a local NVIDIA GeForce RTX 5060 (8 GB).
- Parameters, GFLOPs, latency and ES: measured in a separate Google Colab session (NVIDIA Tesla T4 GPU; Intel Xeon CPU, 2 vCPUs, 4 threads). Accuracy and latency therefore come from different machines, so ES is a relative index for this setup.
- Latency: batch size 1, FP32, 224×224 input, forward pass only (preprocessing and face detection excluded).
- Accuracy differences to NexiEmotionNet (Welch's t-test): ResNet-18 +4.60 points (p < 0.0001), MobileNetV2 +2.14 points (p = 0.0016), EfficientNet-B0 −0.41 points (p = 0.3483, not significant).
- NexiEmotionNet has the fewest parameters and the lowest GPU latency, but needs more FLOPs and has higher CPU latency than the three baselines. Its efficiency advantage is therefore confined to model size and GPU latency.
- GPU latency at batch size 1 can be dominated by kernel-launch overhead, so GPU latency and ES are not a measure of computational cost.
- - The notebook's saved outputs for the latency cells (sections 15 and 15c) were produced on the local RTX 5060 machine and differ from the paper; the latency values reported in the paper and in this README were measured in a separate Google Colab session (Tesla T4 GPU, Xeon CPU).
- The notebook's saved outputs for the latency cells (sections 15 and 15c) were produced on the local RTX 5060 machine and differ from the paper; the latency values reported in the paper and in this README were measured in a separate Google Colab session (Tesla T4 GPU, Xeon CPU).

## Ablation study (RAF-DB, mean ± SD over 5 seeds)

| Configuration | CBAM | Focal loss | Accuracy (%) | Macro-F1 (%) | Fear+Disgust recall (%) |
|---|---|---|---|---|---|
| (a) Standard CNN | ✗ | ✗ | 78.92 ± 0.27 | 69.00 ± 0.51 | 36.67 ± 1.43 |
| (b) CNN + CBAM | ✓ | ✗ | 79.60 ± 0.86 | 69.26 ± 0.82 | 38.36 ± 1.10 |
| (c) CNN + focal loss | ✗ | ✓ | 78.42 ± 0.49 | 68.96 ± 0.71 | 40.40 ± 1.94 |
| (d) NexiEmotionNet | ✓ | ✓ | 78.81 ± 0.77 | 69.30 ± 1.07 | 43.23 ± 1.71 |

Neither CBAM nor focal loss gives a significant gain in overall accuracy; both tend to raise the mean recall of
Fear and Disgust (exploratory analysis, post-hoc metric; p-values are uncorrected and none of the 12 component
tests is significant after Holm correction). See the paper for the per-class results and all statistical tests.

## Repository contents

```
NexiEmotionNet/
├── NexiEmotionNet_experiments.ipynb   # complete experiment notebook (run top to bottom)
├── requirements.txt                   # Python packages
├── data/README.md                     # how to obtain RAF-DB and the expected folder layout
├── CITATION.cff
├── LICENSE
└── .gitignore
```

## Environment

The training runs (accuracy, ablation, statistics) were produced with:

| Item | Version |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 (8 GB) |
| CPU / RAM | Intel Core i5-12400F (6 cores, 12 logical processors) / 48 GB |
| OS | Windows 10 (build 19045) |
| Python | 3.13.7 |
| PyTorch / torchvision | 2.11.0+cu128 / 0.26.0+cu128 |
| CUDA / cuDNN | 12.8 / 9.19.0 |

Parameters, FLOPs, latency and the efficiency score were measured in a separate Google Colab session:

| Item | Version |
|---|---|
| GPU | NVIDIA Tesla T4 (15.6 GB) |
| CPU / RAM | Intel Xeon @ 2.00 GHz (2 vCPUs) / 12.7 GB |
| OS | Linux 6.6.159 |
| Python | 3.13.16 |
| PyTorch / torchvision | 2.14.1+cu130 / 0.29.1+cu130 |
| CUDA / cuDNN | 13.0 / 9.28.0 |

Install a CUDA build of PyTorch first (see <https://pytorch.org> for the command that matches your driver), for example:

```bash
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

All computations use FP32 (TF32 disabled) with `cudnn.deterministic = True` and `cudnn.benchmark = False`.
`torch.use_deterministic_algorithms` is not enabled, so bit-identical results across machines are not guaranteed;
expect small differences in accuracy on different hardware.

## How to reproduce

1. Obtain RAF-DB from its authors (it cannot be redistributed here) and place `RAF DB Dataset.zip` next to the
   notebook. See [`data/README.md`](data/README.md) for the expected layout. The archive used in the paper has
   12,271 training and 3,068 test images (15,339 in total), used as provided.
2. Open `NexiEmotionNet_experiments.ipynb` and run the cells from top to bottom. The notebook trains
   NexiEmotionNet, the three ablation variants and the three baselines for seeds 0–4 (30 epochs, batch size 64),
   measures parameters, FLOPs and latency, and runs the statistical tests.
3. Every finished run is saved as a JSON file in `NexiEmotionNet_results/runs/`. If the kernel stops you can
   re-run the notebook and finished runs are skipped. Tables and figures are written to
   `NexiEmotionNet_results/tables/` and `NexiEmotionNet_results/figures/`.

Training uses an NVIDIA GPU and takes several hours for all 35 runs (5 seeds × 7 configurations: the four
ablation configurations, which include the complete model, and three baselines).
Latency measurement protocol (same for all models, one Colab Tesla T4 session): GPU, batch size 1, FP32, 50
warm-up iterations and five blocks of 200 timed iterations with CUDA synchronization; CPU, 4 threads, 20 warm-up
iterations and three blocks of 100 iterations. The CPU figures are indicative only, because 4 threads exceed the
2 available vCPUs.

## Training configuration

| Setting | Value |
|---|---|
| Input | 224×224 RGB, resized with bilinear interpolation (antialiased), values in [0, 1], normalised with mean = std = 0.5 |
| Augmentation (training only, in this order) | horizontal flip (p = 0.5), rotation ±10° (nearest neighbour, zero fill, no expansion), colour jitter (brightness, contrast, saturation factors in [0.8, 1.2], hue shift in [−0.2, 0.2]) |
| Optimizer | AdamW, base lr 1e-3 (overridden by the scheduler), weight decay 0.01, β₂ = 0.999, β₁ cycled between 0.85 and 0.95 by OneCycleLR |
| Scheduler | OneCycleLR, max_lr 1e-3, epochs 30, steps_per_epoch 192 (5,760 steps), pct_start 0.3 (9 warm-up epochs), cosine annealing, div_factor 25 (initial lr 4e-5), final_div_factor 1e4 (final lr 4e-9), three_phase = False, stepped every batch |
| Loss | focal loss, γ = 2.0, constant α = 0.25, no class weights or resampling (cross-entropy in ablation variants a and b) |
| Epochs / batch size | 30 / 64 |
| Dropout | 0.4 after global average pooling |
| CBAM | simplified (average-pool channel branch only, max-pool branch omitted), reduction ratio 16, 7×7 spatial convolution |
| Evaluation | final-epoch model on the RAF-DB test split (resize and normalise only), no validation set, no checkpoint selection, no hyper-parameter search |
| Seeds | 0, 1, 2, 3, 4 (Python, NumPy and PyTorch CPU/CUDA generators; data order from a generator with the same seed; 4 data-loader workers) |

## Citation

If you use this code, please cite the paper (details to be completed after publication):

```bibtex
@article{kadwal_nexiemotionnet,
  title   = {NexiEmotionNet: A Parameter-Efficient Channel-Spatial Attention Convolutional Neural Network for Facial Emotion Recognition},
  author  = {Kadwal, Mohit and Ingle, Maya},
  journal = {TO BE ADDED},
  year    = {TO BE ADDED}
}
```

GitHub also offers a "Cite this repository" button based on [`CITATION.cff`](CITATION.cff).

## License

The code is released under the MIT License (see [`LICENSE`](LICENSE)). RAF-DB is **not** part of this repository
and is subject to its own license from the dataset authors.

## Contact

Mohit Kadwal, Prestige Institute of Engineering Management and Research, Indore, India.
