# SILVANet (SINA-Net v3): log diagnosis, Restormer limitations, new components, protocol

This document explains every change from `legacy/sina_net_v2.py` (the code that produced the
Kaggle log) to `silvanet.py`.

**Honesty note.** Nothing here has been trained on a GPU yet. The code is verified on CPU by
71 unit tests (including real 2-process DDP and torchrun runs on the gloo backend, downloader, checkpoint and budget tests) and an end-to-end synthetic smoke run. Every number in the final tables must come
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
| 10 | DPDD and SIDD never found | The datasets were not attached to the notebook at all. On top of that, the generic scanner requires a literal `train` folder (l.439): DPDD uses `train_c`, SIDD has no split folders, and Kaggle moved datasets under `/kaggle/input/datasets/<owner>/<slug>`. | **Automatic download** of every missing dataset from verified mirrors (section 4). Layout-aware loaders for every source layout, including the `.mat` and PNG SIDD validation blocks. `discover_root` searches the configured path, `/kaggle/input` and the download folder. |
| 11 | DPDD precision | DPDD ships 16-bit PNGs. `PIL.convert('RGB')` (l.536) truncates them to 8 bits. | `read_image` uses OpenCV `IMREAD_UNCHANGED` and divides by 65535. |
| 12 | *(not a bug)* Test100 98 pairs | An earlier version of this table called this a matching bug. It is not: the official Test100 split distributed with Restormer contains **98** pairs (verified from the archive). | Kept as is. Pairing still falls back to stem and token-normalised names (`rain-001` <-> `norain-001`) for mirrors that rename files. |
| 13 | 448 ms per 256x256 image; FLOPs not comparable | fp32-forced FFT/einsum; 49x materialised `unfold` neighbourhoods; a 1x1 conv on 10*C raw-PSD channels with values up to 1e5. thop was measured at **256x256**, while the table's Restormer figure (35.31) is 140.99 GMACs / 4, i.e. **128x128**. thop also ignores FFT/unfold/einsum. | `FlopCounterMode` + analytic FFT/grid-sample/attention MACs, reported at 128x128 **and** 256x256, plus AMP latency at 256 and 720p and peak memory. |
| 14 | Leaky validation | A random 3% of crops (consecutive GoPro frames are near-duplicates). | Whole sequences or scenes are held out (`split_holdout`), with a guard band when no sequence ids exist. |

---

## 2. Restormer's documented limitations and how SILVANet answers them

| Restormer limitation | Evidence | SILVANet component | Closest prior art and the difference |
|---|---|---|---|
| MDTA is *channel* attention: one spatially invariant C x C mixing matrix per head, with no content-adaptive spatial aggregation and no notion of direction. Motion blur and rain streaks are oriented line processes. | Stripformer, DiNAT-IR and HOGformer all add spatial or orientation cues on top of Restormer-style backbones. | **N1 OSLA**, Orientation-Steered Line Attention (steerable form). Head h attends over K samples on a digital line at the fixed basis angle h*pi/H; the heads form a rotation-equivariant fan. Per pixel, the fan is steered by the Di Zenzo structure-tensor orientation theta(x) and coherence c(x), following steerable-filter theory: w_h = H * softmax_h(kappa * c * cos 2(theta - phi_h) + b_h). Samples are integer shifts (no grid_sample). Cost is O(HW*K). | Stripformer uses fixed H/V strips. Deformable attention learns offsets, which can collapse or drift. Neighbourhood attention uses isotropic windows. HOGformer uses HOG statistics inside attention, and Gabformer guides attention with Gabor filters. None of them **steer the sampling geometry** with an analytic orientation field plus a rotation-equivariant head fan, as far as our Dec-2026 search found. |
| Global statistics differ between 128-384px training patches and full-resolution test images (train/test inconsistency). | TLC: +0.65 dB for Restormer on GoPro *without retraining*, by localising the statistics at test time. | **N2 FLTA**, Footprint-Locked Transposed Attention. MDTA's covariance attention is estimated on fixed win x win footprints, so train and test see the same function by construction. Default: non-overlapping windows with a half-window grid offset on alternate blocks (reflect padding, no cyclic wrap). The `overlap` mode blends 50%-overlap windows with a periodic-Hann partition of unity (about 4x the cost; ablation). | TLC converts global ops to local ones **only at test time**, which is a post-hoc mismatch. HAT/Swin use spatial window attention, not channel covariance, and partition hard. FLTA locks the footprint during training as well and blends smoothly. |
| Processing is frequency-agnostic. Blur attenuates bands; rain and noise add bands. | FFTformer (CVPR'23) gains about 1 dB over Restormer on GoPro with patch-FFT attention and FFN. | **N3 SW-FFN**, Short-Time-Fourier Wiener FFN. The value branch of the gated FFN goes through a short-time 2D FFT over 8x8 patches whose grid shifts by half a patch on alternate blocks, so seams never line up across depth (the `overlap` mode is a sqrt-Hann WOLA with perfect reconstruction; both are unit-tested). Each channel, frequency and patch gets a scale-invariant learned Wiener gain G = \|X\|^2 / (\|X\|^2 + lambda_cf E_patch), multiplied by a learned boost exp(beta_cf). The boost lets blur-attenuated bands be re-amplified, while G suppresses rain and noise bands content-adaptively. | FFTformer's DFFN uses static weights on **non-overlapping** 8x8 patches (block artifacts, not content-adaptive). "Pushing the limits of the Wiener filter" uses overlapping-block Wiener denoising with a learned noise level, at pixel level and not inside a transformer FFN. The ablations isolate overlap (`swffn_static`) and adaptivity (`dffn_static`). |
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
Mixer_i = OSLA (even i, dilation cycling 1,2,3) | FLTA (odd i, footprint 16/16/8 at L1/L2/L3, alternating half-window shift)
SW-FFN patch grid alternates a half-patch shift block to block
dims 48-96-192-384, Restormer-style PixelUnshuffle/PixelShuffle resampling, identity at init (zero tail)
```

---

## 3. Speed: why the first T4 run was slow, and what changed

The first Kaggle run (T4 x2) took **3.69 s/iteration** at 128px x 8, which would have meant about
150 h for 150K iterations. Measured latency was 325 ms (fp32) and 346 ms (AMP) at 256px. Causes and fixes:

| Cause | Fix |
|---|---|
| AMP picked **bfloat16**. T4 (Turing, sm_75) has no bf16 hardware; PyTorch reports it as "supported" via slow emulation, which is why AMP was *slower* than fp32. | bf16 only on compute capability >= 8 (A100/H100/L4). **fp16 + GradScaler** (tensor cores) on T4/P100/V100. |
| Only one GPU used. | **DistributedDataParallel**, auto-spawned with one process per GPU when the script is run as a file (`!python silvanet.py ...`) or via `torchrun`. DataParallel is the fallback when the code is pasted into a notebook cell. The configured batch is global and split across GPUs. |
| OSLA used `grid_sample` (fp32, with a slow scatter-based backward) on K x C x H x W tensors. | Steerable formulation: a fixed fan of digital lines read by integer slicing in fp16, plus per-pixel steering weights. |
| SW-FFN and FLTA used 4x-overlapped `unfold`/`fold` (im2col) in fp32 on expanded channels. | Reshape-based patches and windows with an alternating half-offset grid. The overlap versions remain as ablations. |
| Gradient checkpointing was on, recomputing every block. | Off by default; it switches on automatically after an OOM in single-process runs. |
| Every training crop converted a full 1280x720 frame to float32. | Decode as uint8, crop, then convert. |

CPU proxy, same machine: training step at 2x128^2 went from 5.9 s to 2.4 s, and inference at
256^2 from 3.8 s to 1.7 s. The T4 gain should be larger, because CPU timings show neither the bf16
emulation penalty nor the slow GPU backward of `grid_sample`. **Verify on your GPU with
`--mode profile`**: it prints GPU s/step, loader s/batch, which of the two is the bottleneck,
per-module forward time, and the projected hours.

## 4. Datasets: automatic download

Every dataset a task needs is now obtained automatically (`--download auto`, the default). The
code first reuses attached Kaggle inputs and earlier downloads, and downloads only what is still
missing. `--mode download` fetches without training. Restormer's original Google Drive files now
return 404, so the code uses Hugging Face mirrors. Each source below was checked on 2026-12-05:
the repo exists and is public, and the folder layout was read from each archive's central
directory.

| Task | Dataset | Source (first choice -> fallback) | Size |
|---|---|---|---|
| deblur | GoPro train + test | `laoduanaaa/Image_Restoration_Datasets` (mirror of Restormer's zips: `train/{input,target}` 2103, `test/GoPro` 1111) -> `snah/GOPRO_Large` (official) | 4.1 + 2.4 GB |
| deblur | HIDE (test only) | same mirror, `test/HIDE` 2025 | 4.2 GB |
| derain | Rain13K + Rain100H/L, Test100/1200/2800 | same mirror (13711 train; 100/100/98/1200/2800 test) -> `dronefreak/Rain13K` | 1.2 + 1.4 GB |
| denoise | SIDD-Medium sRGB + official 1280 validation blocks | `cdtrejo/sidd-medium-lmdb` (per-file PNGs) + mirror `val.zip` / `test1.zip` (`.mat`) -> mirror `train.zip` | ~13 GB (`--sidd_pairs 010`: ~6.6 GB) + 0.8 GB |
| defocus | DPDD (C, L, R views) | mirror (`{split}/{inputC,inputL,inputR,target}`) -> `JacobLinCool/DPDD` (original `dd_dp_dataset_png`) | 11.8 + 2.6 GB |

Notes:

- **Kaggle needs Internet on** (Notebook settings > Internet). Downloads go to a scratch folder
  (`/kaggle/tmp/silvanet_data`, or `/tmp/silvanet_data`), not to `/kaggle/working`, which only
  persists 20 GB. Override with `--data_root`.
- Free disk space is checked before each archive. Archives are deleted after extraction, and
  extraction refuses paths that would escape the target folder.
- Optional: a Kaggle secret or environment variable `HF_TOKEN` raises Hugging Face's anonymous
  rate limits.
- Tested for real in this environment: SIDD validation blocks (the PNG copy matches the official
  `.mat` bit for bit), all five Rain test sets, GoPro test and HIDE. The training archives (GoPro
  4.1 GB, Rain13K 1.2 GB, SIDD 13 GB, DPDD 11.8 GB) were not downloaded here. Their layouts were
  read from the archives and are covered by replica tests.
- The datasets keep their original licences. The mirrors are third-party re-uploads of the
  official files.

## 5. Running it on Kaggle (T4 x2)

**Batch size, time budget and checkpoints.**

- *Auto batch* (`--batch_mode auto`): at each progressive patch size the trainer measures the
  largest batch whose real forward+backward fits each GPU, keeps 85% of it (up to
  `--max_batch_per_gpu 32`), and multiplies by the GPU count.
- *Multi-crop loading*: each decoded 1280x720 frame gives up to 4 crops, so Kaggle's 4 CPUs keep
  up with the larger batches.
- *Time budget* (`--time_budget_hours`, default 10 on Kaggle): after 40 iterations the speed is
  measured and the cosine schedule and stages are shortened to finish inside the session
  (`--budget_mode fit`). With `--budget_mode pause`, training stops at the budget and resumes
  next session.
- *Checkpoints*:
  - `latest.pth`: every `ckpt_every` iterations and at least every 20 minutes.
  - `ckpt_XXXXXXX.pth`: every `save_every`=5000 iterations; the last 3 are kept.
  - `best_ema.pth`: best validation score.
  - `<run>_final_ema_fp16.pth`: deployable EMA weights.
  - `checkpoints.json`: manifest of every save.
  - Saved on interrupt / SIGTERM.
- *Resume*: `--resume_from auto` resumes from the run folder, or from a previous session's output
  attached under `/kaggle/input`. If the newest checkpoint is corrupt, it falls back to an older one.
- *Pasted into a notebook cell?* The code recovers its own source, writes it to a file, and starts
  it with `torchrun`, so both T4s use DDP instead of the slower DataParallel.

Save the file into the working directory once (a notebook cell starting with
`%%writefile silvanet.py`, or upload it). Then run it **as a script**, so that DDP can start one
process per GPU:

```bash
python silvanet.py --mode download --task deblur     # optional: fetch missing datasets only
python silvanet.py --mode profile --task deblur      # 1 min: confirms GPU time per step and projected hours
python silvanet.py --mode full --task deblur --total_iters 150000
```

If you prefer explicit control: `torchrun --nproc_per_node=2 silvanet.py --mode full --task deblur`.

Other tasks and modes:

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

Inside a notebook, `import silvanet; silvanet.main(mode="full", task="deblur")` also uses DDP, because the
workers can import `silvanet`. Code pasted directly into a cell falls back to DataParallel.
Optional: `--compile true` fuses the elementwise parts of OSLA and SW-FFN (the first iterations
are slow while it compiles).

**Multi-session training (12 h limit).** Save the notebook version so `/kaggle/working/runs/...`
becomes an output dataset, attach it to the next session, and pass
`--resume_from /kaggle/input/<your-output>/runs/silvanet_deblur/latest.pth`. The optimizer,
EMA, scaler, iteration counter and history are restored.

**Budget.** Restormer trained 300K iterations on 8 GPUs. If you cannot match that, report your
iteration count next to the table, and compare ablations at an equal budget (the ablation suite
does this automatically).

---

## 6. What gets produced (`runs/<run>/`)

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

## 7. Ablation suite (`ABLATIONS` in `silvanet.py`)

Each row is trained with an identical recipe and budget and evaluated at full resolution:
full model; FLTA-only; OSLA-only; OSLA without steering; OSLA without the head fan;
**FLTA -> global MDTA (Restormer)**; FLTA without overlap blending; **SW-FFN -> GDFN
(Restormer)**; SW-FFN without Wiener adaptivity; **SW-FFN -> DFFN-style (FFTformer)**;
FLTA without window shift; FLTA Hann-overlap windows; SW-FFN WOLA overlap; LQC -> add; LQC -> concat; LQC -> v2 Hilbert gate; LayerNorm -> GroupNorm(1,C) (v2); without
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
