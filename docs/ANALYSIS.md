# SILVANet (SINA-Net v3): log diagnosis, Restormer limitations, new components, protocol

This document explains every change from `legacy/sina_net_v2.py` (the code that produced the
Kaggle log) to `silvanet.py`.

**Honesty note.** Nothing here has been trained on a GPU yet. The code is verified on CPU by
45 unit tests and an end-to-end synthetic smoke run. Every number in the final tables must come
from your own Kaggle run. The design targets the documented failure modes of Restormer, and the
ablation suite measures whether each component actually pays for itself.

---

## 1. What the v2 log actually shows

| # | Symptom in the log | Root cause (file:line in `legacy/sina_net_v2.py`) | Fix in `silvanet.py` |
|---|---|---|---|
| 1 | GoPro 29.21 / HIDE 25.83 / Rain100H 24.97 dB, far below Restormer | **Wrong evaluation protocol.** Every test image is centre-cropped to 128x128 (`TF.center_crop`, l.211-212). Published numbers use full images (GoPro is 1280x720). | Full-resolution evaluation (`Evaluator`). Footprint-safe tiling with raised-cosine blending only on OOM (`restore`, `forward_tiled`). |
| 2 | Deraining numbers not comparable | pyiqa `psnr` is RGB, but Restormer/DiNAT-IR report deraining on the **Y channel**. pyiqa's default `ssim` *is* Y, so PSNR and SSIM used different channels. | `METRIC_PROTOCOL`: Y (MATLAB `rgb2ycbcr`) for Rain100H/L, Test100/1200/2800; RGB for GoPro/HIDE/SIDD/DPDD; 8-bit quantisation as in saved-PNG evaluation; MATLAB-style Gaussian SSIM. |
| 3 | `Resumed from epoch 393` with `epochs = 15` | `range(393, 15)` is empty, so **no training happened in that run** and the code went straight to inference. | Iteration-based training. If the checkpoint is past `total_iters`, it prints that and tells you how to continue (`Trainer.train`). |
| 4 | LR schedule | `CosineAnnealingLR(T_max=epochs=15)` stepped per epoch over 393 epochs cycles the LR up and down about 26 times (l.1097). | Linear warmup + one cosine decay per *iteration* to `min_lr`. |
| 5 | Inference used the last weights | `latest.pth` was resumed and evaluated. `best.pth` was never loaded. | EMA weights (decay 0.999); `best_ema.pth` is selected on held-out training images and loaded before evaluation. |
| 6 | One model vs. task-specific baselines | GoPro and Rain13K were merged, and Rain13K was cut to a **fixed** 2103 of 13711 images via `linspace` (l.581), so 85% of the rain data was never seen. Restormer/DiNAT-IR train one model per task. | `--task deblur/derain/denoise/defocus` (Restormer protocol). `all_in_one` uses a sampler that re-draws every stage. |
| 7 | Loss trades PSNR away | LPIPS (0.1) + SSIM (0.5) loss (l.116) for a PSNR benchmark. | Charbonnier + 0.1 orthonormal-FFT L1 (frequency loss, MIMO-UNet/FFTformer style). LPIPS is optional. |
| 8 | Tiny training signal | Patch 128, batch 3 (l.85-87). | Progressive patches 128->192->256 with batch 8/4/2. Gradient checkpointing keeps it within 16 GB. |
| 9 | Train/test inconsistency | `GroupNorm(1, C)` normalises over H*W (l.793-819). The Wiener unit and coherence gate take **whole-row FFTs**. All three depend on image size. TLC (Chu et al., ECCV'22) measured this effect at **0.65 dB** for Restormer on GoPro (32.92 -> 33.57 with test-time local statistics). | Per-pixel LayerNorm. Every new operator has compact, fixed support, which `tests/test_silvanet.py::test_footprint_locality` proves. |
| 10 | DPDD and SIDD never found | The generic scanner requires a literal `train` folder (l.439). DPDD uses `train_c`, SIDD has no split folders, and Kaggle moved datasets under `/kaggle/input/datasets/<owner>/<slug>`. | Layout-aware loaders (`dpdd_samples`, `sidd_samples`, `.mat` validation blocks) plus `discover_root`, which searches `/kaggle/input` when a configured path is empty. |
| 11 | DPDD precision | DPDD ships 16-bit PNGs. `PIL.convert('RGB')` (l.536) truncates them to 8 bits. | `read_image` uses OpenCV `IMREAD_UNCHANGED` and divides by 65535. |
| 12 | Test100 98/100 pairs | Exact-basename matching only. | Matching by relative path, then stem, then token-normalised stem (`rain-001` <-> `norain-001`), then index (with a report of what was done). |
| 13 | 448 ms per 256x256 image; FLOPs not comparable | fp32-forced FFT/einsum; 49x materialised `unfold` neighbourhoods; a 1x1 conv on 10*C raw-PSD channels with values up to 1e5. thop was measured at **256x256**, while the table's Restormer figure (35.31) is 140.99 GMACs / 4, i.e. **128x128**. thop also ignores FFT/unfold/einsum. | `FlopCounterMode` + analytic FFT/grid-sample/attention MACs, reported at 128x128 **and** 256x256, plus AMP latency at 256 and 720p and peak memory. |
| 14 | Leaky validation | A random 3% of crops (consecutive GoPro frames are near-duplicates). | Whole sequences or scenes are held out (`split_holdout`), with a guard band when no sequence ids exist. |

---

## 2. Restormer's documented limitations and how SILVANet answers them

| Restormer limitation | Evidence | SILVANet component | Closest prior art and the difference |
|---|---|---|---|
| MDTA is *channel* attention: one spatially invariant C x C mixing matrix per head, with no content-adaptive spatial aggregation and no notion of direction. Motion blur and rain streaks are oriented line processes. | Stripformer, DiNAT-IR and HOGformer all add spatial or orientation cues on top of Restormer-style backbones. | **N1 OSLA**, Orientation-Steered Line Attention. Each head attends over K bilinear samples on a line at angle theta(x) + h*pi/H + delta_h, where theta comes from the Di Zenzo multichannel structure tensor of the features (parameter-free, no gradient). The heads form a star neighbourhood that rotates with the local structure. Cost is O(HW*K) instead of O(HW*k^2). | Stripformer uses fixed H/V strips. Deformable attention learns offsets, which can collapse or drift. Neighbourhood attention uses isotropic windows. HOGformer uses HOG statistics inside attention, and Gabformer guides attention with Gabor filters. None of them **steer the sampling geometry** with an analytic orientation field plus a rotation-equivariant head fan, as far as our Dec-2026 search found. |
| Global statistics differ between 128-384px training patches and full-resolution test images (train/test inconsistency). | TLC: +0.65 dB for Restormer on GoPro *without retraining*, by localising the statistics at test time. | **N2 FLTA**, Footprint-Locked Transposed Attention. MDTA's covariance attention is estimated on fixed win x win footprints (stride win/2), and the outputs are blended with a periodic-Hann partition of unity (sums to exactly 1, so seamless). Train and test see the same function by construction. | TLC converts global ops to local ones **only at test time**, which is a post-hoc mismatch. HAT/Swin use spatial window attention, not channel covariance, and partition hard. FLTA locks the footprint during training as well and blends smoothly. |
| Processing is frequency-agnostic. Blur attenuates bands; rain and noise add bands. | FFTformer (CVPR'23) gains about 1 dB over Restormer on GoPro with patch-FFT attention and FFN. | **N3 SW-FFN**, Short-Time-Fourier Wiener FFN. The value branch of the gated FFN goes through an overlapping WOLA STFT (sqrt-Hann, 50% overlap, perfect reconstruction, unit-tested). Each channel, frequency and patch gets a scale-invariant learned Wiener gain G = \|X\|^2 / (\|X\|^2 + lambda_cf E_patch), multiplied by a learned boost exp(beta_cf). The boost lets blur-attenuated bands be re-amplified, while G suppresses rain and noise bands content-adaptively. | FFTformer's DFFN uses static weights on **non-overlapping** 8x8 patches (block artifacts, not content-adaptive). "Pushing the limits of the Wiener filter" uses overlapping-block Wiener denoising with a learned noise level, at pixel level and not inside a transformer FFN. The ablations isolate overlap (`swffn_static`) and adaptivity (`dffn_static`). |
| Skip connections are concatenated unconditionally, so residual degradation in encoder features is copied into the decoder. | - | **N4 LQC**, Local Quadrature-Coherence skip gate. A fixed complex Gabor bank (4 orientations) measures the local magnitude-squared coherence between encoder and decoder features, smoothed with a fixed non-negative kernel (so coherence lies in [0,1] by Cauchy-Schwarz, unit-tested). That coherence drives a per-channel gate. | This is the v2 idea made correct. v2 used whole-row Hilbert FFTs (size-dependent) and a *learnable* smoother that can turn negative and break the [0,1] bound. |
| No fidelity signal: the output carries no indication of where it may be wrong. | - | **N5**: a detached Laplace-scale head (gradient-isolated, so PSNR is untouched; unit-tested), split-conformal pixel intervals, sparsification/AUSE, and a **precision-weighted x8 self-ensemble** (weights b^-2, product of experts) reported separately as "SILVANet+". | Uniform x8 TTA (EDSR+) averages blindly. Ours weights each geometric view per pixel by its own predicted confidence. |

The v2 Cohen-class idea is kept in spirit. The spectrogram used by SW-FFN is the
*non-negative* member of Cohen's class (a Wigner-Ville distribution smoothed by the window's
own WVD). The v2 unit squared a pseudo-WVD, which loses its sign meaning, and fed raw 1e5-range
PSDs to a conv, which caused the fp16 overflow that v2 patched by forcing fp32.

### Architecture

```
input --conv3x3--> [L0: LocalBlock x2] --down--> [L1: SILVA x3] --down--> [L2: SILVA x3] --down--> [L3: SILVA x4]
                         |                            |                         |                       |
output <--+input-- tail <- refine x2 <- [L0 dec x2] <-LQC- [L1 dec x3] <-LQC- [L2 dec x3] <-LQC- up <-----+
                                    \__ detached scale head -> log b (uncertainty)

SILVA block (block i):  x += Mixer_i(LN(x));   x += SW-FFN(LN(x))
Mixer_i = OSLA (even i, dilation cycling 1,2,3) | FLTA (odd i, footprint 16/16/8 at L1/L2/L3)
dims 48-96-192-384, Restormer-style PixelUnshuffle/PixelShuffle resampling, identity at init (zero tail)
```

---

## 3. Running it on Kaggle

```bash
pip install -q opencv-python-headless   # usually preinstalled; pyiqa is optional (LPIPS only)
python silvanet.py --mode smoke          # 1-2 min CPU self-test of the whole pipeline
python silvanet.py --mode full --task deblur  --total_iters 150000
python silvanet.py --mode full --task derain  --total_iters 150000
python silvanet.py --mode full --task denoise --total_iters 100000
python silvanet.py --mode full --task defocus --dpdd_mode dual --total_iters 100000
python silvanet.py --mode ablate --task deblur --ablation_iters 20000 --ablation_test_images 100
python silvanet.py --mode report --task deblur      # rebuild tables/figures from saved JSON
```

Inside a notebook: `import silvanet; silvanet.main(mode="full", task="deblur", total_iters=150000)`.

**Multi-session training (12 h limit).** Save the notebook version so `/kaggle/working/runs/...`
becomes an output dataset, attach it to the next session, and pass
`--resume_from /kaggle/input/<your-output>/runs/silvanet_deblur/latest.pth`. The optimizer,
EMA, scaler, iteration counter and history are restored.

**Budget.** Restormer trained 300K iterations on 8 GPUs. If you cannot match that, report your
iteration count next to the table, and compare ablations at an equal budget (the ablation suite
does this automatically).

---

## 4. What gets produced (`runs/<run>/`)

| Output | Content |
|---|---|
| `report/tables.md`, `tables.tex`, `summary.csv` | Paper tables: deblur (GoPro+HIDE), derain (5 sets, Y), SIDD, DPDD, complexity, uncertainty fidelity, footprint consistency, explainability, ablations. Literature rows are included with their sources. |
| `report/figures/training_curves` | Losses (Charbonnier/FFT/NLL), batch and EMA-val PSNR, LR and patch-size schedule. |
| `report/figures/per_image_gain` | Histogram of output-input PSNR gain, plus an input-vs-output scatter per test set (where the gains come from). |
| `report/figures/error_spectra` | Radial power spectrum of the input error vs. the SILVANet error: which frequency bands are recovered. |
| `report/figures/footprint_consistency` | PSNR vs. inference tile size. A flat curve means train/test consistency. Compare with the MDTA and GroupNorm ablations. |
| `report/figures/uncertainty_sparsification` | Sparsification vs. oracle curves (AUSE). |
| `report/figures/pareto_gopro` | PSNR vs. GMACs@128 (bubble = parameters) against the literature. |
| `report/figures/ablation_deltas` | Delta-PSNR per removed or replaced component. |
| `explain/*_restoration` | Input / output / GT / \|error\| / predicted uncertainty, with the Spearman correlation between error and uncertainty. |
| `explain/*_orientation_steering` | Structure-tensor orientation field (hue) x coherence (value), the actual OSLA sampling lines drawn on the image, and attended-distance and entropy maps per level. |
| `explain/*_spectral_wiener` | SW-FFN radial gain curves for every block (encoder to decoder), 2D gain spectra, and low/mid/high band gain maps: which frequencies are suppressed or boosted, and where. |
| `explain/*_gates_and_channel_attention` | LQC skip gates and quadrature coherence per level, and FLTA channel-attention entropy per footprint. |
| `explain/*_lam_fidelity` | LAM-style progressive-blur integrated-gradient attribution (Gu & Dong, CVPR'21), diffusion index, and a **deletion test** of explanation faithfulness (attribution order vs. random order). |
| `explain/erf` | Effective receptive field (Luo et al., NeurIPS'16) and the radius containing 90% of gradient mass. |

---

## 5. Ablation suite (`ABLATIONS` in `silvanet.py`)

Each row is trained with an identical recipe and budget and evaluated at full resolution:
full model; FLTA-only; OSLA-only; OSLA without steering; OSLA without the head fan;
**FLTA -> global MDTA (Restormer)**; FLTA without overlap blending; **SW-FFN -> GDFN
(Restormer)**; SW-FFN without Wiener adaptivity; **SW-FFN -> DFFN-style (FFTformer)**;
LQC -> add; LQC -> concat; LQC -> v2 Hilbert gate; LayerNorm -> GroupNorm(1,C) (v2); without
FFT loss; mixer -> v2 KL-DiNA; and a **Restormer-like** skeleton (MDTA + GDFN + concat). The
footprint-consistency spread is recorded for every row, which directly tests the train/test
consistency claim.

---

## Sources

- Chu et al., *Improving Image Restoration by Revisiting Global Information Aggregation* (TLC), ECCV 2022. [arXiv:2112.04491](https://arxiv.org/abs/2112.04491), [code + Restormer-Local 33.57 dB](https://github.com/megvii-research/TLC)
- *DiNAT-IR: Exploring Dilated Neighborhood Attention for High-Quality Image Restoration*, 2025. [arXiv:2507.17892](https://arxiv.org/abs/2507.17892)
- Kong et al., *Efficient Frequency Domain-based Transformers for High-Quality Image Deblurring* (FFTformer), CVPR 2023. [paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Kong_Efficient_Frequency_Domain-Based_Transformers_for_High-Quality_Image_Deblurring_CVPR_2023_paper.pdf)
- *Pushing the Limits of the Wiener Filter in Image Denoising*. [arXiv:2303.16640](https://arxiv.org/abs/2303.16640)
- *Gradient as Conditions: Rethinking HOG for All-in-one Image Restoration* (HOGformer). [arXiv:2504.09377](https://arxiv.org/abs/2504.09377)
- *Gabor-guided transformer for single image deraining*. [arXiv:2403.07380](https://arxiv.org/abs/2403.07380)
- Zamir et al., *Restormer*, CVPR 2022; Tsai et al., *Stripformer*, ECCV 2022; Gu & Dong, *LAM*, CVPR 2021; Luo et al., *Effective Receptive Field*, NeurIPS 2016; Ilg et al., *Uncertainty estimates and multi-hypotheses for optical flow* (sparsification/AUSE), ECCV 2018; Angelopoulos & Bates, *conformal prediction* tutorial, 2021.
