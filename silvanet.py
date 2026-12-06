"""
SILVANet (SINA-Net v3): Steered, Footprint-Locked, Spectral-Wiener U-Net for image restoration.

Single-file, Kaggle-ready framework: data discovery, training, full-image evaluation,
explainability, uncertainty/fidelity, ablations, complexity benchmarking, and
paper-ready tables and figures.

Why v3 exists (diagnosis of the SINA-Net v2 Kaggle log, see docs/ANALYSIS.md):
  1. Evaluation measured something other than the published protocol: every test image
     was CENTER-CROPPED to 128x128 (`TF.center_crop(patch_size)`), deraining PSNR was
     computed on RGB instead of the Y channel, and pyiqa's default `ssim` was on Y while
     `psnr` was on RGB. The numbers in the tables cannot be compared with Restormer/DiNAT-IR.
  2. No training happened in the logged run: the checkpoint said epoch 393 while
     `Config.epochs = 15`, so `range(393, 15)` was empty and the code silently went to
     inference. The epoch-based cosine schedule (T_max=15) also cycled the LR up and down
     roughly 26 times over those 393 epochs.
  3. The model that was evaluated was `latest.pth`, not `best.pth`.
  4. One multi-task model (GoPro + Rain13K, Rain13K subsampled to a FIXED 2103/13711
     images via linspace) was compared against task-specific Restormer/DiNAT-IR models,
     with LPIPS + SSIM losses that trade PSNR for perceptual quality, 128px patches and
     batch 3.
  5. Train-test inconsistency: GroupNorm(1, C) normalizes over H*W, and the Wiener unit and
     coherence gate take FFTs along whole rows. Both depend on image size, so 128px
     training and full-image testing see different statistics. TLC (Chu et al., ECCV'22)
     reports that the same issue costs Restormer 0.65 dB on GoPro.
  6. DPDD/SIDD were never found: they were not attached to the notebook, the generic scanner
     requires the literal folder 'train' ('train_c' in DPDD, no split folder in SIDD), and 16-bit
     DPDD PNGs were truncated by PIL. v3 downloads every missing dataset automatically from
     verified Hugging Face mirrors (Restormer's Google Drive files now return 404).
  7. Speed: 448 ms per 256x256 image came from fp32-forced FFT/einsum paths, 49x
     materialised unfold neighbourhoods, and a 10*C-channel 1x1 conv on raw PSD values.
     FLOPs were reported at 256x256 next to baselines quoted at 128x128.

What is new in v3. Each item answers a documented Restormer limitation and can be
switched off for ablation:
  N1  OSLA  Orientation-Steered Line Attention. Each head attends along a line whose
            direction comes from the multichannel structure tensor (Di Zenzo) of the
            features. A rotation-equivariant fan of heads (head h is offset by h*pi/H)
            covers every orientation relative to the local structure. Motion blur and
            rain streaks are anisotropic line processes. Restormer's MDTA is spatially
            invariant channel attention, Stripformer only uses fixed H/V strips, and
            neighbourhood attention uses isotropic windows. K samples per head instead of
            k^2 gives O(HW*K) cost.
  N2  FLTA  Footprint-Locked Transposed Attention. Restormer-style channel (covariance)
            attention whose Gram matrices are computed on fixed-size windows with 50%
            overlap and blended with a periodic-Hann partition of unity. The statistics
            have the same support at train and test, so TLC is unnecessary by
            construction, and blending is seamless with no window artifacts.
  N3  SW-FFN Short-Time-Fourier Wiener FFN. The value branch of the gated FFN is filtered
            in an overlapping WOLA STFT, sqrt-Hann at 50% overlap with perfect
            reconstruction. The gain is a scale-invariant, content-adaptive Wiener term
            |X|^2 / (|X|^2 + lambda_cf * E_patch) times a learned per-frequency boost, so it
            can attenuate rain or noise bands and re-amplify blur-attenuated bands. The
            spectrogram is the non-negative member of Cohen's class, which fixes the v2
            unit (it squared a pseudo-WVD and fed raw 1e5-range PSDs to a conv) while
            keeping its time-frequency lineage. Compared with FFTformer's DFFN
            (non-overlapping 8x8 patches, static weights), it adds overlap-add and content
            adaptivity, both of which are ablated.
  N4  LQC   Local Quadrature-Coherence skip gate, the v2 coherence idea made correct. A
            fixed complex Gabor bank with compact support (no whole-row FFT, so
            size-invariant) and fixed non-negative smoothing, which guarantees
            coherence in [0,1] by Cauchy-Schwarz. The learnable smoothing in v2 could go
            negative and break that bound.
  N5  Fidelity  A detached Laplace-scale head (no PSNR interference), split-conformal
            pixel intervals, sparsification/AUSE, and precision-weighted x8 self-ensemble
            ("SILVANet+", reported separately).
  Explainability: orientation fields with sampling glyphs, per-band Wiener gain maps and
  spectra, coherence gates, channel-attention entropy, attended-distance maps,
  effective receptive fields, LAM-style progressive-blur integrated-gradient attribution
  with diffusion index, and deletion-curve explanation fidelity.

Usage (Kaggle cell or CLI):
    python silvanet.py --mode smoke                      # CPU end-to-end self-test on synthetic data
    python silvanet.py --mode download --task denoise    # fetch any missing dataset (Kaggle: Internet on)
    python silvanet.py --mode full --task deblur         # train GoPro -> eval GoPro/HIDE -> explain -> report
    python silvanet.py --mode full --task derain         # Rain13K -> Rain100H/L, Test100/1200/2800 (Y channel)
    python silvanet.py --mode eval --task deblur         # evaluate best EMA checkpoint only
    python silvanet.py --mode ablate --task deblur --ablation_iters 20000
    python silvanet.py --mode report                     # rebuild tables/figures from saved JSON
Any Config field can be overridden: --total_iters 300000 --dims "(48,96,192,384)".
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import csv
import dataclasses
import glob
import json
import math
import os
import random
import re
import shutil
import sys
import tarfile
import time
import warnings
import zipfile
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch.utils.data import DataLoader, Dataset, Sampler

try:
    import cv2  # 16-bit PNG support (DPDD) and fast decoding
    cv2.setNumThreads(0)
except Exception:  # pragma: no cover
    cv2 = None
from PIL import Image

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    def tqdm(x=None, **kwargs):
        return x

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:  # optional: only used when lambda_lpips > 0 or for LPIPS reporting
    import pyiqa  # type: ignore
except Exception:  # pragma: no cover
    pyiqa = None


# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
@dataclass
class Config:
    # ---------------- run ----------------
    mode: str = "full"            # full | train | eval | explain | ablate | report | benchmark | profile | download | smoke
    task: str = "deblur"          # deblur | derain | denoise | defocus | all_in_one
    run_name: str = ""            # default: f"silvanet_{task}"
    work_dir: str = "/kaggle/working/runs" if os.path.isdir("/kaggle/working") else "./runs"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42
    amp: bool = True
    amp_dtype: str = "auto"       # auto (bf16 if supported else fp16) | fp16 | bf16
    deterministic: bool = False

    # ---------------- data (hints; auto-discovered under kaggle_input_root if wrong) ----------------
    kaggle_input_root: str = "/kaggle/input"
    path_gopro: str = "/kaggle/input/datasets/jishnuparayilshibu/a-curated-list-of-image-deblurring-datasets/DBlur/Gopro"
    path_hide: str = "/kaggle/input/datasets/jishnuparayilshibu/a-curated-list-of-image-deblurring-datasets/DBlur/HIDE"
    path_dpdd: str = "/kaggle/input/dpdd-dataset"
    path_rain13k: str = "/kaggle/input/datasets/quangtrnminh/rain13kdataset"
    path_sidd: str = "/kaggle/input/sidd-small-srgb-only"
    dpdd_mode: str = "single"     # single (center view, 3ch) | dual (L+R views, 6ch)
    download: str = "auto"        # auto (download only what is missing) | always | never
    data_root: str = ""           # download location; default: /kaggle/tmp/silvanet_data (scratch disk) or ./data
    sidd_pairs: str = "both"      # both (_010 + _011, Restormer protocol, ~13 GB) | 010 (~6.6 GB)
    keep_archives: bool = False   # keep downloaded zips after extraction
    num_workers: int = 4
    val_images: int = 24          # whole images held out of TRAIN (group/sequence-aware)
    val_crop: int = 256
    max_test_images: int = 0      # 0 = full test sets; >0 caps each (quick runs / ablations)

    # ---------------- model ----------------
    dims: Tuple[int, ...] = (48, 96, 192, 384)
    heads: Tuple[int, ...] = (1, 2, 4, 8)
    enc_blocks: Tuple[int, ...] = (2, 3, 3)
    bottleneck_blocks: int = 4
    dec_blocks: Tuple[int, ...] = (3, 3, 2)
    refinement_blocks: int = 2
    ffn_expansion: float = 2.66
    norm: str = "ln"              # ln (per-pixel LayerNorm, size-invariant) | gn (v2 GroupNorm(1,C), ablation)
    mixer: str = "alternate"      # alternate (OSLA/FLTA) | alternate_mdta | osla | flta | mdta | kl_dina
    level0_block: str = "local"   # local (cheap conv block at full res) | silva
    osla_samples: int = 7
    osla_dilations: Tuple[int, ...] = (1, 2, 3)
    osla_steer: bool = True       # structure-tensor steering (False -> fixed, image-aligned fan)
    osla_fan: bool = True         # rotation-equivariant head fan (False -> all heads on one line)
    osla_rho: float = 1.5         # structure-tensor integration scale (Gaussian sigma, feature pixels)
    flta_windows: Tuple[int, ...] = (32, 16, 16, 8)   # per level footprint (feature pixels)
    flta_mode: str = "shift"      # shift (fast, alternating half-window offset) | fixed | overlap (Hann-blended, ~4x cost)
    ffn: str = "swffn"            # swffn | swffn_static | dffn_static | gdfn
    stft_patch: int = 8
    stft_mode: str = "shift"      # shift (fast, alternating half-patch offset) | fixed | overlap (sqrt-Hann WOLA, ~4x cost)
    skip_fusion: str = "lqc"      # lqc | add | concat | legacy
    uncertainty_head: bool = True

    # ---------------- training ----------------
    total_iters: int = 150_000
    warmup_iters: int = 2_000
    lr: float = 3e-4
    min_lr: float = 1e-6
    weight_decay: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.999
    grad_clip: float = 0.01       # Restormer's value
    # (fraction of total_iters, patch, batch); patches must be multiples of 8
    progressive: Tuple[Tuple[float, int, int], ...] = ((0.35, 128, 8), (0.30, 192, 4), (0.35, 256, 2))
    ema_decay: float = 0.999
    grad_checkpoint: bool = False # per-block activation checkpointing (auto-enabled on OOM in single-process runs)
    multi_gpu: str = "auto"       # auto (DDP when >1 GPU and run as a script, else DataParallel) | ddp | dp | off
    compile: bool = False         # torch.compile the training model (fuses OSLA/SW-FFN elementwise ops; first steps slow)
    ddp_port: int = 29533
    resume_from: str = "auto"     # auto: newest run_dir checkpoint, else <kaggle_input_root>/**/<run_name>/latest.pth
                                  # (previous session's output attached as input); or a .pth file / run folder
    batch_mode: str = "auto"      # auto: largest batch that fits each GPU at every patch size | fixed: `progressive`
    max_batch_per_gpu: int = 32
    auto_batch_margin: float = 0.85
    crops_per_image: int = 0      # crops cut from each decoded frame (0 = auto: 4 for big batches)
    time_budget_hours: float = 10.0 if os.path.isdir("/kaggle") else 0.0   # Kaggle sessions stop at 12 h
    budget_mode: str = "fit"      # fit: shorten the schedule to finish in budget | pause: stop at budget, resume next session
    save_every: int = 5_000       # numbered ckpt_XXXXXXX.pth (full state)
    save_every_minutes: float = 20.0   # refresh latest.pth at least this often
    keep_last: int = 3            # numbered checkpoints kept (latest.pth and best_ema.pth always kept)
    config_json: str = ""         # load all settings from a JSON file (used by the notebook DDP launcher)
    log_every: int = 100
    val_every: int = 2_000
    ckpt_every: int = 2_000
    resume: bool = True
    charbonnier_eps: float = 1e-3
    lambda_fft: float = 0.1
    lambda_lpips: float = 0.0     # >0 only for perceptual runs (hurts PSNR-oriented benchmarks)
    lambda_nll: float = 1.0       # trains ONLY the detached uncertainty head

    # ---------------- evaluation ----------------
    tile: int = 0                 # 0 = full image (auto-fallback to tiles on OOM)
    tile_overlap: int = 64
    tta: bool = False             # also report SILVANet+ (precision-weighted x8 self-ensemble; 8x cost)
    save_images: int = 4
    conformal_alpha: float = 0.1
    calib_pixels_per_image: int = 20_000

    # ---------------- explainability / report ----------------
    explain_samples: int = 2
    explain_crop: int = 256
    lam_steps: int = 24
    lam_sigma: float = 6.0
    erf_images: int = 6
    consistency_footprints: Tuple[int, ...] = (128, 256, 512, 0)   # 0 = full image

    # ---------------- ablation ----------------
    ablation_iters: int = 20_000
    ablation_patch: int = 128
    ablation_batch: int = 8
    ablation_test_images: int = 100
    ablation_list: Tuple[str, ...] = ()    # empty = all registered ablations

    # ---------------- derived (do not set) ----------------
    in_channels: int = 3
    out_channels: int = 3

    def __post_init__(self):
        if not self.run_name:
            self.run_name = f"silvanet_{self.task}"
        assert len(self.dims) == 4 and len(self.heads) == 4, "4-level U-Net expected"
        assert len(self.enc_blocks) == 3 and len(self.dec_blocks) == 3
        for d, h in zip(self.dims, self.heads):
            assert d % h == 0, f"dim {d} not divisible by heads {h}"
        for frac, p, b in self.progressive:
            assert p % 8 == 0, f"progressive patch {p} must be divisible by 8"
        assert self.stft_patch % 2 == 0
        self.in_channels = 6 if (self.task == "defocus" and self.dpdd_mode == "dual") else 3

    @property
    def run_dir(self) -> str:
        return os.path.join(self.work_dir, self.run_name)


def _coerce(value: str, default: Any) -> Any:
    if isinstance(default, bool):
        return value.lower() in ("1", "true", "yes", "y", "on")
    if isinstance(default, int) and not isinstance(default, bool):
        return int(float(value))
    if isinstance(default, float):
        return float(value)
    if isinstance(default, (tuple, list)):
        v = ast.literal_eval(value)
        if isinstance(v, (int, float, str)):
            v = (v,)
        return tuple(tuple(x) if isinstance(x, list) else x for x in v)
    return value


def parse_config(argv: Optional[Sequence[str]] = None, **overrides) -> Config:
    """CLI parser that tolerates Jupyter/Kaggle's injected arguments (-f kernel.json)."""
    defaults = Config()
    parser = argparse.ArgumentParser(description="SILVANet", allow_abbrev=False)
    for f in dataclasses.fields(Config):
        if f.name in ("in_channels", "out_channels"):
            continue
        parser.add_argument(f"--{f.name}", type=str, default=None)
    args, _unknown = parser.parse_known_args(argv)
    kwargs = {}
    if args.config_json:
        base = load_json(args.config_json, {}) or {}
        names = {f.name for f in dataclasses.fields(Config)}
        kwargs.update({k: (tuple(tuple(x) if isinstance(x, list) else x for x in v) if isinstance(v, list) else v)
                       for k, v in base.items() if k in names})
    for f in dataclasses.fields(Config):
        raw = getattr(args, f.name, None)
        if raw is not None:
            kwargs[f.name] = _coerce(raw, getattr(defaults, f.name))
    kwargs.update(overrides)
    return Config(**kwargs)


def set_seed(seed: int, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def amp_settings(cfg: Config) -> Tuple[bool, torch.dtype]:
    if not (cfg.amp and cfg.device.startswith("cuda") and torch.cuda.is_available()):
        return False, torch.float32
    dev = torch.device(cfg.device)
    major = torch.cuda.get_device_capability(dev if dev.index is not None else 0)[0]
    if cfg.amp_dtype == "bf16" or (cfg.amp_dtype == "auto" and major >= 8):
        return True, torch.bfloat16
    # Turing (T4), Volta, Pascal: no native bf16 (torch reports it as 'supported' via slow
    # emulation, which made AMP slower than fp32 on Kaggle T4). fp16 + GradScaler uses tensor cores.
    return True, torch.float16


def ensure_dir(path: str) -> str:
    try:
        os.makedirs(path, exist_ok=True)
    except OSError:
        pass
    return path


def save_json(obj: Any, path: str):
    ensure_dir(os.path.dirname(path) or ".")
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating,)) else str(o))
    os.replace(tmp, path)


def load_json(path: str, default: Any = None) -> Any:
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:
        return default


def device_type_of(x: torch.Tensor) -> str:
    return "cuda" if x.is_cuda else "cpu"


# ==============================================================================
# 2. IMAGE I/O + METRICS (MATLAB/BasicSR-compatible protocols)
# ==============================================================================
IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def is_image(path: str) -> bool:
    return path.lower().endswith(IMG_EXTS)


def read_image(path: str) -> np.ndarray:
    """Float32 HWC RGB in [0, 1]. Preserves 16-bit precision (DPDD ships 16-bit PNGs:
    PIL's convert('RGB') silently truncates them to 8 bits)."""
    img = None
    if cv2 is not None:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is not None:
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        if img.shape[2] == 4:
            img = img[:, :, :3]
        img = img[:, :, ::-1]  # BGR -> RGB
        if img.dtype == np.uint16:
            return np.ascontiguousarray(img.astype(np.float32) / 65535.0)
        return np.ascontiguousarray(img.astype(np.float32) / 255.0)
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return np.ascontiguousarray(arr)


def to_tensor(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float()


def tensor_to_uint8(t: torch.Tensor) -> np.ndarray:
    return (t.detach().float().clamp(0, 1).cpu().permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)


def save_image(t: torch.Tensor, path: str):
    ensure_dir(os.path.dirname(path) or ".")
    Image.fromarray(tensor_to_uint8(t[:3])).save(path)


def quantize8(x: torch.Tensor) -> torch.Tensor:
    """What every published number does implicitly: results are saved as 8-bit PNGs."""
    return torch.round(x.clamp(0, 1) * 255.0) / 255.0


def rgb_to_y(x: torch.Tensor) -> torch.Tensor:
    """MATLAB rgb2ycbcr luma (BT.601, 16-235 range) on [0,1] RGB -> [0,1] Y."""
    w = x.new_tensor([65.481, 128.553, 24.966]).view(1, 3, 1, 1)
    return ((x * w).sum(1, keepdim=True) + 16.0) / 255.0


def psnr_t(pred: torch.Tensor, target: torch.Tensor, y_channel: bool = False, crop: int = 0) -> torch.Tensor:
    pred, target = pred.float(), target.float()
    if y_channel:
        pred, target = rgb_to_y(pred), rgb_to_y(target)
    if crop > 0:
        pred, target = pred[..., crop:-crop, crop:-crop], target[..., crop:-crop, crop:-crop]
    mse = (pred - target).pow(2).flatten(1).mean(1).clamp_min(1e-12)
    return 10.0 * torch.log10(1.0 / mse)


_SSIM_WIN_CACHE: Dict[Tuple[str, int], torch.Tensor] = {}


def _ssim_window(device: torch.device, size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    key = (str(device), size)
    if key not in _SSIM_WIN_CACHE:
        ax = torch.arange(size, dtype=torch.float64) - (size - 1) / 2.0
        g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
        g = (g / g.sum()).float()
        _SSIM_WIN_CACHE[key] = torch.outer(g, g).view(1, 1, size, size).to(device)
    return _SSIM_WIN_CACHE[key]


def ssim_t(pred: torch.Tensor, target: torch.Tensor, y_channel: bool = False, crop: int = 0) -> torch.Tensor:
    """Gaussian-window SSIM ('valid' filtering, as MATLAB ssim / BasicSR calculate_ssim);
    per-channel average for RGB."""
    pred, target = pred.float(), target.float()
    if y_channel:
        pred, target = rgb_to_y(pred), rgb_to_y(target)
    if crop > 0:
        pred, target = pred[..., crop:-crop, crop:-crop], target[..., crop:-crop, crop:-crop]
    C = pred.shape[1]
    win = _ssim_window(pred.device).expand(C, 1, 11, 11)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu1 = F.conv2d(pred, win, groups=C)
    mu2 = F.conv2d(target, win, groups=C)
    s11 = F.conv2d(pred * pred, win, groups=C) - mu1 ** 2
    s22 = F.conv2d(target * target, win, groups=C) - mu2 ** 2
    s12 = F.conv2d(pred * target, win, groups=C) - mu1 * mu2
    ssim_map = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s11 + s22 + c2))
    return ssim_map.flatten(1).mean(1)


# Per-benchmark protocol, matching what the cited papers do.
METRIC_PROTOCOL: Dict[str, Dict[str, Any]] = {
    "GoPro": dict(y=False, quantize=True),
    "HIDE": dict(y=False, quantize=True),
    "Rain100H": dict(y=True, quantize=True),
    "Rain100L": dict(y=True, quantize=True),
    "Test100": dict(y=True, quantize=True),
    "Test1200": dict(y=True, quantize=True),
    "Test2800": dict(y=True, quantize=True),
    "SIDD": dict(y=False, quantize=True),
    "DPDD": dict(y=False, quantize=False),   # 16-bit data; evaluated in float like Restormer's DPDD script
}


def protocol_for(name: str) -> Dict[str, Any]:
    return METRIC_PROTOCOL.get(name, dict(y=False, quantize=True))


# ==============================================================================
# 3. DATASET DISCOVERY + PAIRING (layout-aware loaders for every supported source)
# ==============================================================================
@dataclass
class Sample:
    deg: Tuple[str, ...]          # 1 path (or 2 for dual-pixel DPDD: L, R)
    clean: str
    group: str = ""               # sequence / scene id (for leakage-free validation split)


_DIR_INDEX: Dict[Tuple[str, int], List[Tuple[str, Dict[str, str]]]] = {}


def dir_index(root: str, max_depth: int = 8) -> List[Tuple[str, Dict[str, str]]]:
    """[(dirpath, {lowercase_child_dir: real_name})] for every directory under root (cached)."""
    key = (os.path.abspath(root), max_depth)
    if key in _DIR_INDEX:
        return _DIR_INDEX[key]
    out: List[Tuple[str, Dict[str, str]]] = []
    if os.path.isdir(root):
        base_depth = os.path.abspath(root).rstrip(os.sep).count(os.sep)
        for dirpath, dirnames, _ in os.walk(root, followlinks=True):
            depth = os.path.abspath(dirpath).count(os.sep) - base_depth
            if depth >= max_depth:
                dirnames[:] = []
            out.append((dirpath, {d.lower(): d for d in dirnames}))
    _DIR_INDEX[key] = out
    return out


def child(d: str, names: Sequence[str]) -> Optional[str]:
    if not d or not os.path.isdir(d):
        return None
    try:
        entries = {e.lower(): e for e in os.listdir(d) if os.path.isdir(os.path.join(d, e))}
    except OSError:
        return None
    for n in names:
        if n.lower() in entries:
            return os.path.join(d, entries[n.lower()])
    return None


def list_images(d: str) -> List[str]:
    out = []
    for dirpath, _, files in os.walk(d, followlinks=True):
        out.extend(os.path.join(dirpath, f) for f in files if is_image(f))
    return sorted(out)


_TOKEN_RE = re.compile(r"(norain|rainy|rain|noisy|clean|groundtruth|gt|input|target|blur|sharp|degraded|lq|hq)", re.I)


def _norm_key(stem: str) -> str:
    s = _TOKEN_RE.sub("", stem.lower())
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


def _seq_group(path: str, root: str) -> str:
    rel = os.path.relpath(os.path.dirname(path), root)
    if rel not in (".", ""):
        return rel
    stem = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r"[-_]?\d+$", "", stem)


def pair_images(deg_dir: str, clean_dir: str, tag: str = "") -> List[Sample]:
    """Match by relative path, then stem, then token-normalised stem (rain-001 <-> norain-001),
    then by index only if counts agree. Reports what it did instead of silently dropping."""
    degs, cleans = list_images(deg_dir), list_images(clean_dir)
    if not degs or not cleans:
        return []

    def uniq(d: Dict[str, List[str]]) -> Dict[str, str]:
        return {k: v[0] for k, v in d.items() if len(v) == 1}

    by_rel: Dict[str, List[str]] = {}
    by_stem: Dict[str, List[str]] = {}
    by_norm: Dict[str, List[str]] = {}
    for c in cleans:
        by_rel.setdefault(os.path.splitext(os.path.relpath(c, clean_dir))[0].lower(), []).append(c)
        stem = os.path.splitext(os.path.basename(c))[0]
        by_stem.setdefault(stem.lower(), []).append(c)
        by_norm.setdefault(_norm_key(stem), []).append(c)
    r_rel, r_stem, r_norm = uniq(by_rel), uniq(by_stem), uniq(by_norm)
    pairs: List[Sample] = []
    for d in degs:
        rel = os.path.splitext(os.path.relpath(d, deg_dir))[0].lower()
        stem = os.path.splitext(os.path.basename(d))[0]
        c = r_rel.get(rel) or r_stem.get(stem.lower()) or r_norm.get(_norm_key(stem))
        if c is not None:
            pairs.append(Sample((d,), c, _seq_group(d, deg_dir)))
    if len(pairs) < len(degs) and len(degs) == len(cleans) and len(pairs) < 0.9 * len(degs):
        print(f"  [{tag}] name matching found {len(pairs)}/{len(degs)}; equal counts -> pairing by sorted index")
        return [Sample((d,), c, _seq_group(d, deg_dir)) for d, c in zip(degs, cleans)]
    if len(pairs) < len(degs):
        print(f"  [{tag}] matched {len(pairs)}/{len(degs)} degraded images ({len(cleans)} clean available)")
    return pairs


# ---------------- per-dataset layouts ----------------
DEG_NAMES = ["blur", "input", "degraded", "lq"]
CLEAN_NAMES = ["sharp", "target", "gt", "clean", "groundtruth"]


def gopro_samples(root: str, split: str) -> List[Sample]:
    """Layouts handled: Kaggle DBlur (<split>/{blur,sharp}); Restormer zips (train/{input,target},
    test/GoPro/{input,target}); official GOPRO_Large (<split>/<sequence>/{blur,sharp})."""
    if not os.path.isdir(root):
        return []
    split_dirs = [d for d, _ in dir_index(root, 5) if os.path.basename(d).lower() == split.lower()]
    for sd in sorted(split_dirs, key=len):
        named = child(sd, ["GoPro", "gopro", "GOPRO"])        # Restormer test zip: test/GoPro/...
        for base in ([named] if named else []) + [sd]:
            b, s = child(base, DEG_NAMES), child(base, CLEAN_NAMES)
            if b and s:
                out = pair_images(b, s, f"GoPro/{split}")
                if out:
                    return out
        out = []
        for seq in sorted(os.listdir(sd)):                      # GOPRO_Large: one folder per sequence
            sp = os.path.join(sd, seq)
            b, s = child(sp, ["blur"]), child(sp, ["sharp"])
            if b and s:
                for smp in pair_images(b, s, f"GoPro/{split}/{seq}"):
                    smp.group = seq
                    out.append(smp)
        if out:
            return out
    return []


def hide_samples(root: str) -> List[Sample]:
    """Layouts: Kaggle DBlur (HIDE/{blur,sharp}); Restormer zip (test/HIDE/{input,target});
    original release (HIDE_dataset/{test,GT})."""
    if not os.path.isdir(root):
        return []
    names = [("blur", "sharp"), ("input", "target"), ("test", "gt")]
    # only folders under a path that names HIDE: a generic input/target folder (e.g. GoPro's) must
    # never be mistaken for HIDE
    root_named = "hide" in os.path.basename(os.path.abspath(root)).lower()
    cands = [d for d, kids in dir_index(root, 6)
             if (root_named or "hide" in os.path.relpath(d, root).lower()) and "train" not in os.path.basename(d).lower()
             and any(a in kids and b in kids for a, b in names)]
    for d in sorted(cands, key=lambda p: (0 if "test" in p.lower() else 1, len(p))):
        for a, b in names:
            da, db = child(d, [a]), child(d, [b])
            out = pair_images(da, db, "HIDE") if da and db else []
            if out:
                return out
    return []


RAIN_TEST_SETS = ("Rain100H", "Rain100L", "Test100", "Test1200", "Test2800")


def rain_samples(root: str, split: str, subset: Optional[str] = None) -> List[Sample]:
    """Layouts: Restormer zips (train/Rain13K/{input,target}, test/<set>/{input,target}), Kaggle
    rain13kdataset, Hugging Face dronefreak/Rain13K (train/{input,target}). Note: the official
    Test100 split has 98 pairs."""
    if not os.path.isdir(root):
        return []
    pairs_names = [("input", "target"), ("rain", "norain"), ("rainy", "gt"), ("data", "gt")]
    idx = dir_index(root, 7)
    if split == "train":
        cands = [d for d, kids in idx if any(a in kids and b in kids for a, b in pairs_names)
                 and "train" in d.lower().split(os.sep)[-4:] and not any(t.lower() in d.lower() for t in RAIN_TEST_SETS)]
        cands.sort(key=lambda p: (0 if "rain13k" in os.path.basename(p).lower() else 1, len(p)))
    else:
        sub = (subset or "test").lower()
        cands = [d for d, kids in idx if any(a in kids and b in kids for a, b in pairs_names)
                 and (os.path.basename(d).lower() == sub or sub in [p.lower() for p in d.split(os.sep)])]
        cands.sort(key=lambda p: (0 if "test" in p.lower() else 1, len(p)))
    for d in cands:
        for a, b in pairs_names:
            da, db = child(d, [a]), child(d, [b])
            if da and db:
                out = pair_images(da, db, f"Rain/{subset or split}")
                if out:
                    return out
    return []


def _dual_views(base: List[Sample], l_dir: str, r_dir: str) -> List[Sample]:
    ls, rs = list_images(l_dir), list_images(r_dir)
    strip = lambda p: re.sub(r"[_-]?[lr]$", "", os.path.splitext(os.path.basename(p))[0].lower())
    lmap, rmap = {strip(p): p for p in ls}, {strip(p): p for p in rs}
    out = [Sample((lmap[strip(s.clean)], rmap[strip(s.clean)]), s.clean, s.group)
           for s in base if strip(s.clean) in lmap and strip(s.clean) in rmap]
    if len(out) < len(base) and len(ls) == len(rs) == len(base):
        out = [Sample((l, r), s.clean, s.group) for l, r, s in zip(ls, rs, base)]
    return out


def dpdd_samples(root: str, split: str, mode: str = "single") -> List[Sample]:
    """DPDD, 16-bit PNG. Layouts: original dd_dp_dataset_png ({split}_{c,l,r}/{source,target}) and
    Restormer zips ({split}/{inputC,inputL,inputR,target})."""
    if not os.path.isdir(root):
        return []
    for d, kids in sorted(dir_index(root, 6), key=lambda t: len(t[0])):
        # Restormer layout
        if os.path.basename(d).lower() == split and "inputc" in kids and "target" in kids:
            base = pair_images(os.path.join(d, kids["inputc"]), os.path.join(d, kids["target"]), f"DPDD/{split}")
            if mode == "single" or not base:
                return base
            if "inputl" in kids and "inputr" in kids:
                return _dual_views(base, os.path.join(d, kids["inputl"]), os.path.join(d, kids["inputr"]))
            print("  [DPDD] dual-pixel views not found; falling back to single (center) view")
            return base
        # original release layout
        if f"{split}_c" not in kids:
            continue
        c_dir = os.path.join(d, kids[f"{split}_c"])
        src, tgt = child(c_dir, ["source"]), child(c_dir, ["target"])
        if not (src and tgt):
            continue
        base = pair_images(src, tgt, f"DPDD/{split}")
        if mode == "single" or not base:
            return base
        l_dir = child(os.path.join(d, kids[f"{split}_l"]), ["source"]) if f"{split}_l" in kids else None
        r_dir = child(os.path.join(d, kids[f"{split}_r"]), ["source"]) if f"{split}_r" in kids else None
        if not (l_dir and r_dir):
            print("  [DPDD] dual-pixel views not found; falling back to single (center) view")
            return base
        return _dual_views(base, l_dir, r_dir)
    return []


def sidd_samples(root: str) -> List[Sample]:
    """SIDD Small/Medium sRGB: <scene>/*NOISY_SRGB_xxx.PNG + *GT_SRGB_xxx.PNG (no split folders)."""
    if not os.path.isdir(root):
        return []
    out = []
    for dirpath, _, files in os.walk(root, followlinks=True):
        fl = {f.lower(): f for f in files}
        for f in files:
            if "noisy" in f.lower() and is_image(f):
                gt = f.lower().replace("noisy", "gt")
                if gt in fl:
                    out.append(Sample((os.path.join(dirpath, f),), os.path.join(dirpath, fl[gt]),
                                      os.path.basename(dirpath)[:4] or os.path.basename(dirpath)))
    return sorted(out, key=lambda s: s.clean)


def sidd_val_mats(root: str) -> Optional[Tuple[str, str]]:
    if not os.path.isdir(root):
        return None
    noisy = glob.glob(os.path.join(root, "**", "ValidationNoisyBlocksSrgb.mat"), recursive=True)
    gt = glob.glob(os.path.join(root, "**", "ValidationGtBlocksSrgb.mat"), recursive=True)
    return (noisy[0], gt[0]) if noisy and gt else None


def sidd_val_png(root: str) -> List[Sample]:
    """The same 1280 official SIDD validation blocks, as PNG crops (Restormer val zip:
    val/SIDD/{input_crops,target_crops})."""
    if not os.path.isdir(root):
        return []
    for d, kids in dir_index(root, 6):
        if "input_crops" in kids and "target_crops" in kids:
            out = pair_images(os.path.join(d, kids["input_crops"]), os.path.join(d, kids["target_crops"]), "SIDD/val")
            if out:
                return out
    return []


def discover_root(cfg: Config, hint: str, probe, keywords: Sequence[str], label: str) -> Optional[str]:
    """Search, in order: the configured path (and folders inside it), kaggle_input_root (Kaggle moved
    datasets under /kaggle/input/datasets/<owner>/<slug>), and the download directory. Never the
    configured path's parent: for a bad path like '/none' that would scan the whole filesystem."""
    roots = []
    for r in (hint, cfg.kaggle_input_root, resolve_data_root(cfg, create=False)):
        r = os.path.abspath(r) if r else ""
        if r and r != os.sep and os.path.isdir(r) and r not in roots:
            roots.append(r)
    for r in roots:
        if r == roots[0] and hint and os.path.abspath(hint) == r and probe(r):   # only the configured path is
            return r                                                              # probed as a whole
        cands = [d for d, _ in dir_index(r, 6) if d != r and any(k in os.path.basename(d).lower() for k in keywords)]
        for d in sorted(cands, key=len)[:12]:
            if probe(d):
                print(f"  [{label}] found at {d}")
                return d
    return None


# Per-dataset probes: what must exist for a dataset root to be usable.
def _probe(key: str, root: str, need_train: bool, cfg: Config) -> bool:
    if key == "gopro":
        return bool(gopro_samples(root, "test")) and (not need_train or bool(gopro_samples(root, "train")))
    if key == "hide":
        return bool(hide_samples(root))
    if key == "rain13k":  # all five benchmark sets must be present
        return all(rain_samples(root, "test", t) for t in RAIN_TEST_SETS) and (not need_train or bool(rain_samples(root, "train")))
    if key == "sidd":
        has_test = sidd_val_mats(root) is not None or bool(sidd_val_png(root))
        return has_test and (not need_train or bool(sidd_samples(root)))
    if key == "dpdd":
        mode = cfg.dpdd_mode if cfg.task == "defocus" else "single"
        return bool(dpdd_samples(root, "test", mode)) and (not need_train or bool(dpdd_samples(root, "train", mode)))
    raise ValueError(key)


DATASET_HINT = {"gopro": "path_gopro", "hide": "path_hide", "rain13k": "path_rain13k", "sidd": "path_sidd", "dpdd": "path_dpdd"}
DATASET_KEYWORDS = {"gopro": ["gopro"], "hide": ["hide"], "rain13k": ["rain"], "sidd": ["sidd"],
                    "dpdd": ["dpdd", "dd_dp", "defocus", "dual"]}
TASK_DATASETS = {"deblur": ["gopro", "hide"], "derain": ["rain13k"], "denoise": ["sidd"], "defocus": ["dpdd"],
                 "all_in_one": ["gopro", "hide", "rain13k", "sidd", "dpdd"]}


def locate(cfg: Config, key: str, need_train: bool) -> Optional[str]:
    return discover_root(cfg, getattr(cfg, DATASET_HINT[key]), lambda d: _probe(key, d, need_train, cfg),
                         DATASET_KEYWORDS[key], key)


# ==============================================================================
# 3b. AUTOMATIC DATASET DOWNLOAD
# ==============================================================================
# All sources were checked on 2026-12-05: repo exists, public (not gated), and archive layout read
# from each zip's central directory. Restormer's original Google Drive files now return 404, so the
# primary source is a Hugging Face mirror of exactly those zips; alternatives follow in order.
RESTORMER_MIRROR = "laoduanaaa/Image_Restoration_Datasets"


@dataclass
class DLItem:
    repo: str                              # Hugging Face dataset repo
    path: str = ""                         # one file (zip archives are extracted)
    patterns: Tuple[str, ...] = ()         # or glob patterns for a per-file download
    train_only: bool = False               # skipped for eval-only runs


def download_plan(key: str, cfg: Config) -> List[List[DLItem]]:
    """Alternatives (tried in order) -> items (all required). Sizes are approximate."""
    R = RESTORMER_MIRROR
    if key == "gopro":
        return [[DLItem(R, "Deblurring/Motion_Deblurring/train.zip", train_only=True),     # 4.1 GB, 2103 pairs
                 DLItem(R, "Deblurring/Motion_Deblurring/test1.zip")],                     # 2.4 GB, 1111 pairs
                [DLItem("snah/GOPRO_Large", "GOPRO_Large.zip")]]                           # 9.5 GB, official
    if key == "hide":
        return [[DLItem(R, "Deblurring/Motion_Deblurring/test2.zip")]]                     # 4.2 GB, 2025 pairs
    if key == "rain13k":
        return [[DLItem(R, "Deraining/train.zip", train_only=True),                        # 1.2 GB, 13711 pairs
                 DLItem(R, "Deraining/test.zip")],                                         # 1.4 GB, 5 test sets
                [DLItem("dronefreak/Rain13K", patterns=("train/input/*", "train/target/*"), train_only=True),
                 DLItem("dronefreak/Rain13K", patterns=("test/*/input/*", "test/*/target/*"))]]
    if key == "sidd":
        pats = ("raw/train/*/*_SRGB_010.PNG",) + (("raw/train/*/*_SRGB_011.PNG",) if cfg.sidd_pairs == "both" else ())
        return [[DLItem("cdtrejo/sidd-medium-lmdb", patterns=pats, train_only=True),        # SIDD-Medium sRGB PNGs
                 DLItem(R, "Denoising/Real/val.zip"),                                      # 0.3 GB, 1280 val blocks
                 DLItem(R, "Denoising/Real/test1.zip")],                                   # 0.5 GB, official .mat
                [DLItem(R, "Denoising/Real/train.zip", train_only=True),                   # 13.2 GB
                 DLItem(R, "Denoising/Real/val.zip")]]
    if key == "dpdd":
        views = ("c", "l", "r") if (cfg.task == "defocus" and cfg.dpdd_mode == "dual") else ("c",)
        return [[DLItem(R, "Deblurring/Defocus_Deblurring/train.zip", train_only=True),    # 11.8 GB (C, L, R)
                 DLItem(R, "Deblurring/Defocus_Deblurring/test.zip")],                     # 2.6 GB
                [DLItem("JacobLinCool/DPDD", patterns=tuple(f"dd_dp_dataset_png/train_{v}/*" for v in views), train_only=True),
                 DLItem("JacobLinCool/DPDD", patterns=tuple(f"dd_dp_dataset_png/test_{v}/*" for v in views))]]
    raise ValueError(key)


def resolve_data_root(cfg: Config, create: bool = True) -> str:
    """Download location. On Kaggle, prefer the large scratch disk over /kaggle/working, which
    only persists 20 GB of output."""
    if cfg.data_root:
        if create:
            ensure_dir(cfg.data_root)
        return cfg.data_root
    cands = ["/kaggle/tmp/silvanet_data", "/tmp/silvanet_data"] if os.path.isdir("/kaggle") else [os.path.abspath("./data")]
    if not create:
        existing = [c for c in cands if os.path.isdir(c)]
        return existing[0] if existing else cands[0]
    best, best_free = cands[-1], -1
    for c in cands:
        try:
            os.makedirs(c, exist_ok=True)
            free = shutil.disk_usage(c).free
        except OSError:
            continue
        if free > best_free:
            best, best_free = c, free
    return best


def _hf_token() -> Optional[str]:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok
    try:  # Kaggle secret named HF_TOKEN (optional: raises anonymous rate limits)
        from kaggle_secrets import UserSecretsClient  # type: ignore
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None


def _hf_hub():
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=False)
    import huggingface_hub
    return huggingface_hub


def _remote_size(item: DLItem, token: Optional[str]) -> Optional[int]:
    try:
        api = _hf_hub().HfApi(token=token)
        if item.path:
            info = api.get_paths_info(item.repo, [item.path], repo_type="dataset")
            return int(info[0].size) if info else None
        import fnmatch
        prefixes = {p.split("*")[0].rsplit("/", 1)[0] for p in item.patterns}
        total = 0
        for pre in prefixes:
            for f in api.list_repo_tree(item.repo, path_in_repo=pre or None, repo_type="dataset", recursive=True):
                if getattr(f, "size", None) and any(fnmatch.fnmatch(f.path, p) for p in item.patterns):
                    total += int(f.size)
        return total
    except Exception:
        return None


def _http_get(url: str, dest: str, token: Optional[str], retries: int = 5):
    """Resumable HTTP download (fallback when huggingface_hub cannot be used)."""
    import urllib.request
    for attempt in range(retries):
        try:
            have = os.path.getsize(dest) if os.path.exists(dest) else 0
            headers = {"User-Agent": "silvanet-downloader"}
            if have:
                headers["Range"] = f"bytes={have}-"
            if token:
                headers["Authorization"] = f"Bearer {token}"
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                total = int(r.headers.get("Content-Length", 0)) + have
                mode = "ab" if (have and r.status == 206) else "wb"
                with open(dest, mode) as fh, tqdm(total=total, initial=have if mode == "ab" else 0, unit="B",
                                                  unit_scale=True, desc=os.path.basename(dest)) as bar:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
                        if hasattr(bar, "update"):
                            bar.update(len(chunk))
            return
        except Exception as e:
            wait = 5 * 2 ** attempt
            print(f"    download error ({str(e)[:120]}); retry {attempt + 1}/{retries} in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"failed to download {url}")


def _safe_extract(archive: str, dest: str):
    """Extract zip/tar archives, refusing members that would escape `dest` (zip-slip)."""
    dest_abs = os.path.abspath(dest)
    def inside(p):
        return os.path.abspath(os.path.join(dest_abs, p)).startswith(dest_abs + os.sep)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            members = [m for m in z.namelist() if inside(m)]
            for m in tqdm(members, desc=f"extract {os.path.basename(archive)}", leave=False):
                z.extract(m, dest_abs)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            members = [m for m in t.getmembers() if inside(m.name) and (m.isfile() or m.isdir())]
            t.extractall(dest_abs, members=members)
    else:
        raise RuntimeError(f"{archive} is not a zip/tar archive")


def _download_file(item: DLItem, dest_dir: str, token: Optional[str]) -> str:
    out = os.path.join(dest_dir, "_downloads")
    ensure_dir(out)
    try:
        return _hf_hub().hf_hub_download(repo_id=item.repo, filename=item.path, repo_type="dataset",
                                         local_dir=out, token=token)
    except Exception as e:
        print(f"    huggingface_hub download failed ({str(e)[:120]}); falling back to plain HTTP")
        from urllib.parse import quote
        dest = os.path.join(out, item.path.replace("/", "__"))
        _http_get(f"https://huggingface.co/datasets/{item.repo}/resolve/main/{quote(item.path)}", dest, token)
        return dest


def _download_patterns(item: DLItem, dest_dir: str, token: Optional[str]):
    hub = _hf_hub()
    for attempt in range(6):
        try:
            hub.snapshot_download(repo_id=item.repo, repo_type="dataset", allow_patterns=list(item.patterns),
                                  local_dir=dest_dir, token=token, max_workers=8)
            return
        except Exception as e:  # anonymous rate limits (HTTP 429) clear after a few minutes
            wait = 30 * (attempt + 1)
            print(f"    per-file download interrupted ({str(e)[:120]}); resuming in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"failed to download {item.repo} {item.patterns}")


def fetch_item(item: DLItem, dest_dir: str, cfg: Config, token: Optional[str]) -> bool:
    tag = item.path or "+".join(item.patterns)
    import hashlib
    digest = hashlib.sha1(f"{item.repo}|{item.path}|{'|'.join(item.patterns)}".encode()).hexdigest()[:12]
    marker = os.path.join(dest_dir, f".done_{_slug(os.path.basename(item.path) or item.patterns[0])[:24]}_{digest}")
    if os.path.exists(marker):
        return True
    ensure_dir(dest_dir)
    size = _remote_size(item, token)
    is_archive = item.path.lower().endswith((".zip", ".tar", ".tar.gz", ".tgz"))
    need = int((size or 0) * (2.05 if is_archive else 1.05)) + (1 << 30)
    free = shutil.disk_usage(dest_dir).free
    print(f"    {item.repo} :: {tag}  ({(size or 0) / 1e9:.2f} GB; free {free / 1e9:.1f} GB)")
    if size and free < need:
        print(f"    NOT ENOUGH DISK: need ~{need / 1e9:.1f} GB at {dest_dir}. Set --data_root to a larger disk.")
        return False
    try:
        if item.path:
            local = _download_file(item, dest_dir, token)
            if is_archive:
                _safe_extract(local, dest_dir)
                if not cfg.keep_archives:
                    os.remove(local)
        else:
            _download_patterns(item, dest_dir, token)
    except Exception as e:
        print(f"    FAILED: {str(e)[:300]}")
        if "Name or service not known" in str(e) or "Temporary failure" in str(e) or "URLError" in type(e).__name__:
            print("    -> no internet? On Kaggle enable: Notebook settings > Internet > On")
        return False
    with open(marker, "w") as fh:
        fh.write(f"{item.repo} {tag} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    return True


def fetch_dataset(cfg: Config, key: str, need_train: bool) -> Optional[str]:
    token = _hf_token()
    root = os.path.join(resolve_data_root(cfg), key)
    plan = download_plan(key, cfg)
    for i in range(len(plan)):  # a source finished by an earlier run is reused without touching the network
        dest = os.path.join(root, f"src{i}")
        if os.path.isdir(dest) and _probe(key, dest, need_train, cfg):
            return dest
    for i, alt in enumerate(plan):
        items = [it for it in alt if need_train or not it.train_only]
        print(f"  [{key}] downloading (source {i + 1}/{len(plan)}) -> {root}/src{i}")
        dest = os.path.join(root, f"src{i}")
        if all(fetch_item(it, dest, cfg, token) for it in items):
            _DIR_INDEX.clear()
            if _probe(key, dest, need_train, cfg):
                return dest
            print(f"  [{key}] source {i + 1} downloaded but its layout was not recognised; trying the next one")
    return None


def prepare_datasets(cfg: Config, need_train: bool) -> Dict[str, Optional[str]]:
    """Make every dataset the task needs available: reuse attached Kaggle inputs or earlier downloads,
    download only what is missing (download='auto'), everything (='always') or nothing (='never')."""
    status: Dict[str, Optional[str]] = {}
    if cfg.download == "never":
        return status
    print(f"\n=== Datasets for task={cfg.task} (download={cfg.download}, data_root={resolve_data_root(cfg)}) ===")
    for key in TASK_DATASETS[cfg.task]:
        nt = need_train and key != "hide"           # HIDE is test-only (zero-shot)
        found = locate(cfg, key, nt) if cfg.download == "auto" else None
        if found:
            print(f"  [{key}] available at {found}")
            status[key] = found
            continue
        status[key] = fetch_dataset(cfg, key, nt)
        if status[key] is None:
            print(f"  [{key}] could not be obtained automatically; attach it as a Kaggle input or set --{DATASET_HINT[key]}")
    return status


# ==============================================================================
# 4. DATASETS, SAMPLERS, SPLITS
# ==============================================================================
def read_image_raw(path: str) -> Tuple[np.ndarray, float]:
    """Integer HWC RGB array (uint8/uint16, not yet copied) + its full-scale value."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED) if cv2 is not None else None
    if img is not None:
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        img = img[:, :, 2::-1] if img.shape[2] >= 3 else img
        return img, (65535.0 if img.dtype == np.uint16 else 255.0)
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB")), 255.0


def _read_sample_raw(s: Sample):
    raws = [read_image_raw(p) for p in s.deg]
    clean, cs = read_image_raw(s.clean)
    h = min([r[0].shape[0] for r in raws] + [clean.shape[0]])
    w = min([r[0].shape[1] for r in raws] + [clean.shape[1]])
    return [(r[0][:h, :w], r[1]) for r in raws], (clean[:h, :w], cs)


def _to_float(parts) -> np.ndarray:
    return np.concatenate([a.astype(np.float32) / sc for a, sc in parts], axis=2) if len(parts) > 1 else parts[0][0].astype(np.float32) / parts[0][1]


def _read_sample(s: Sample) -> Tuple[np.ndarray, np.ndarray]:
    degs, clean = _read_sample_raw(s)
    return np.ascontiguousarray(_to_float(degs)), np.ascontiguousarray(_to_float([clean]))


def _dihedral_np(a: np.ndarray, k: int) -> np.ndarray:
    a = np.rot90(a, k % 4, axes=(0, 1))
    if k >= 4:
        a = a[:, ::-1]
    return a


class TrainCropDataset(Dataset):
    """Random aligned crops + 8-way dihedral augmentation (Restormer protocol). With crops > 1 one
    decoded frame yields several independent crops (stacked), which cuts PNG decoding per crop."""

    def __init__(self, samples: List[Sample], patch: int, name: str, crops: int = 1):
        self.samples, self.patch, self.name, self.crops = samples, patch, name, crops

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        degs, clean = _read_sample_raw(self.samples[i])
        if self.crops <= 1:
            return self._crop(degs, clean)
        pairs = [self._crop(degs, clean) for _ in range(self.crops)]
        return torch.stack([a for a, _ in pairs]), torch.stack([b for _, b in pairs])

    def _crop(self, degs, clean):
        p = self.patch
        h, w = clean[0].shape[:2]
        y, x = random.randint(0, max(0, h - p)), random.randint(0, max(0, w - p))
        crop = lambda a: a[y:y + p, x:x + p]
        deg = _to_float([(crop(a), sc) for a, sc in degs])          # crop BEFORE float conversion
        clean = _to_float([(crop(clean[0]), clean[1])])
        if deg.shape[0] < p or deg.shape[1] < p:  # symmetric padding never fails on tiny images
            ph, pw = max(0, p - deg.shape[0]), max(0, p - deg.shape[1])
            deg = np.pad(deg, ((0, ph), (0, pw), (0, 0)), mode="symmetric")
            clean = np.pad(clean, ((0, ph), (0, pw), (0, 0)), mode="symmetric")
        k = random.randint(0, 7)
        return to_tensor(_dihedral_np(deg, k)), to_tensor(_dihedral_np(clean, k))


class EvalDataset(Dataset):
    """Full images (benchmark protocol) or fixed centre crops (fast validation only)."""

    def __init__(self, samples: List[Sample], name: str, center_crop: int = 0):
        self.samples, self.name, self.center_crop = samples, name, center_crop

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        deg, clean = _read_sample(self.samples[i])
        if self.center_crop:
            c = self.center_crop
            h, w = deg.shape[:2]
            if h >= c and w >= c:
                y, x = (h - c) // 2, (w - c) // 2
                deg, clean = deg[y:y + c, x:x + c], clean[y:y + c, x:x + c]
        name = os.path.splitext(os.path.basename(self.samples[i].clean))[0]
        return to_tensor(deg), to_tensor(clean), name


class MatBlockDataset(Dataset):
    """SIDD validation blocks (40x32x256x256x3 uint8), the standard SIDD evaluation set."""

    def __init__(self, noisy_mat: str, gt_mat: str, name: str = "SIDD"):
        self.name = name
        self.noisy = self._load(noisy_mat, "ValidationNoisyBlocksSrgb")
        self.gt = self._load(gt_mat, "ValidationGtBlocksSrgb")
        n = self.noisy.shape[0] * self.noisy.shape[1]
        self.noisy = self.noisy.reshape(n, *self.noisy.shape[2:])
        self.gt = self.gt.reshape(n, *self.gt.shape[2:])

    @staticmethod
    def _load(path: str, key: str) -> np.ndarray:
        try:
            from scipy.io import loadmat
            return np.asarray(loadmat(path)[key])
        except NotImplementedError:  # MATLAB v7.3 -> HDF5
            import h5py
            with h5py.File(path, "r") as fh:
                return np.asarray(fh[key]).transpose(4, 3, 2, 1, 0) if fh[key].ndim == 5 else np.asarray(fh[key])

    def __len__(self):
        return self.noisy.shape[0]

    def __getitem__(self, i):
        return (to_tensor(self.noisy[i].astype(np.float32) / 255.0),
                to_tensor(self.gt[i].astype(np.float32) / 255.0), f"block_{i:04d}")


class BalancedInfiniteSampler(Sampler):
    """Each draw picks a task uniformly, then an image uniformly. It re-draws every stage, unlike
    v2's fixed linspace subset, which permanently discarded 85% of Rain13K."""

    def __init__(self, sizes: Sequence[int], num_samples: int, seed: int):
        self.sizes = [s for s in sizes]
        self.offsets = np.cumsum([0] + self.sizes[:-1]).tolist()
        self.num_samples, self.seed = num_samples, seed

    def __len__(self):
        return self.num_samples

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed)
        valid = [i for i, s in enumerate(self.sizes) if s > 0]
        for _ in range(self.num_samples):
            t = valid[int(torch.randint(len(valid), (1,), generator=g))]
            yield self.offsets[t] + int(torch.randint(self.sizes[t], (1,), generator=g))


def split_holdout(samples: List[Sample], n_val: int, seed: int) -> Tuple[List[Sample], List[Sample]]:
    """Hold out whole sequences/scenes when possible. Consecutive GoPro frames are near-duplicates,
    so a random frame split leaks the validation set into training."""
    if n_val <= 0 or len(samples) < 4 * n_val:
        return samples, []
    rng = random.Random(seed)
    groups: Dict[str, List[int]] = {}
    for i, s in enumerate(samples):
        groups.setdefault(s.group, []).append(i)
    val_idx: List[int] = []
    if len(groups) >= 4:
        keys = sorted(groups)
        rng.shuffle(keys)
        for k in keys:
            if len(val_idx) >= n_val:
                break
            if len(val_idx) + len(groups[k]) > max(n_val, int(0.2 * len(samples))):
                continue
            val_idx.extend(groups[k])
        val_idx = val_idx[: max(n_val, len(val_idx))]
        val_set = set(val_idx)
        train = [s for i, s in enumerate(samples) if i not in val_set]
    else:  # contiguous block + guard band against near-duplicate neighbours
        order = sorted(range(len(samples)), key=lambda i: samples[i].clean)
        start = rng.randint(0, len(order) - n_val)
        val_idx = order[start:start + n_val]
        guard = set(order[max(0, start - 5):start + n_val + 5])
        train = [samples[i] for i in order if i not in guard]
    # evenly subsample a big held-out group down to n_val images (keeps validation fast)
    if len(val_idx) > n_val:
        step = len(val_idx) / n_val
        val_idx = [val_idx[int(i * step)] for i in range(n_val)]
    return train, [samples[i] for i in val_idx]


def precrop_large(samples: List[Sample], cache_dir: str, tile: int = 512, max_mp: float = 4.0) -> List[Sample]:
    """One-off tiling of very large training images (SIDD: ~12 MP each) into tile x tile PNG pairs, as
    Restormer's generate_patches_sidd.py does. Otherwise every random crop decodes a 12 MP PNG."""
    out: List[Sample] = []
    n_tiled = 0
    for s in samples:
        if len(s.deg) != 1:
            out.append(s)
            continue
        try:
            with Image.open(s.deg[0]) as im:
                w, h = im.size
        except Exception:
            out.append(s)
            continue
        if w * h <= max_mp * 1e6:
            out.append(s)
            continue
        key = re.sub(r"[^A-Za-z0-9]+", "_", os.path.splitext(os.path.abspath(s.clean))[0])[-96:]
        d = ensure_dir(os.path.join(cache_dir, key))
        marker = os.path.join(d, "tiles.json")
        tiles = load_json(marker, None)
        if tiles is None:
            deg, clean = _read_sample(s)
            tiles = []
            for y in range(0, deg.shape[0] - tile + 1, tile):
                for x in range(0, deg.shape[1] - tile + 1, tile):
                    pd, pc = os.path.join(d, f"{y}_{x}_deg.png"), os.path.join(d, f"{y}_{x}_gt.png")
                    Image.fromarray((deg[y:y + tile, x:x + tile] * 255 + 0.5).astype(np.uint8)).save(pd)
                    Image.fromarray((clean[y:y + tile, x:x + tile] * 255 + 0.5).astype(np.uint8)).save(pc)
                    tiles.append([pd, pc])
            save_json(tiles, marker)
        out.extend(Sample((a,), b, s.group) for a, b in tiles)
        n_tiled += 1
    if n_tiled:
        print(f"  pre-cropped {n_tiled} large images into {tile}px tiles -> {cache_dir}")
    return out


@dataclass
class TaskData:
    train: List[TrainCropDataset] = field(default_factory=list)
    val: Optional[EvalDataset] = None
    tests: Dict[str, Dataset] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)


def _cap(samples: List[Sample], n: int) -> List[Sample]:
    if n <= 0 or len(samples) <= n:
        return samples
    step = len(samples) / n
    return [samples[int(i * step)] for i in range(n)]


def build_task_data(cfg: Config, need_train: bool = True) -> TaskData:
    """Assemble train/val/test sets. Datasets are located among the configured paths, attached Kaggle
    inputs and earlier downloads (see prepare_datasets, which runs first in `run`)."""
    td = TaskData()
    tasks = ["deblur", "derain", "denoise", "defocus"] if cfg.task == "all_in_one" else [cfg.task]
    val_pool: List[Sample] = []
    patch0 = cfg.progressive[0][1]
    print(f"\n=== Data: task={cfg.task} ===")
    for t in tasks:
        tr: List[Sample] = []
        if t == "deblur":
            root = locate(cfg, "gopro", need_train) or locate(cfg, "gopro", False)
            tr = gopro_samples(root, "train") if (root and need_train) else []
            te = gopro_samples(root, "test") if root else []
            hroot = locate(cfg, "hide", False)
            hide = hide_samples(hroot) if hroot else []
            if te:
                td.tests["GoPro"] = EvalDataset(_cap(te, cfg.max_test_images), "GoPro")
            if hide:
                td.tests["HIDE"] = EvalDataset(_cap(hide, cfg.max_test_images), "HIDE")
            print(f"  GoPro train={len(tr)} test={len(te)} | HIDE test={len(hide)} (zero-shot, never trained on)")
        elif t == "derain":
            root = locate(cfg, "rain13k", need_train) or locate(cfg, "rain13k", False)
            tr = rain_samples(root, "train") if (root and need_train) else []
            for sub in RAIN_TEST_SETS:
                s = rain_samples(root, "test", sub) if root else []
                if s:
                    td.tests[sub] = EvalDataset(_cap(s, cfg.max_test_images), sub)
                print(f"  {sub}: {len(s)} pairs" + ("  (the official Test100 split has 98)" if sub == "Test100" else ""))
            print(f"  Rain13K train={len(tr)}")
        elif t == "denoise":
            root = locate(cfg, "sidd", need_train) or locate(cfg, "sidd", False)
            allp = sidd_samples(root) if root else []
            mats = sidd_val_mats(root) if root else None
            vpng = sidd_val_png(root) if (root and not mats) else []
            if mats:
                td.tests["SIDD"] = MatBlockDataset(*mats)
                tr, test_desc = allp, "1280 official validation blocks (.mat)"
            elif vpng:
                td.tests["SIDD"] = EvalDataset(vpng, "SIDD")
                tr, test_desc = allp, f"{len(vpng)} official validation blocks (PNG)"
            else:
                # no official blocks: hold out whole scenes and flag it as non-standard
                tr, held = split_holdout(allp, max(8, len(allp) // 10), cfg.seed + 7)
                if held:
                    td.tests["SIDD"] = EvalDataset(held, "SIDD")
                    td.notes.append("SIDD: official validation blocks not found; reported on held-out scenes "
                                    "(full images). Not comparable to the 1280-block protocol.")
                test_desc = f"{len(held)} held-out scenes (non-standard)"
            print(f"  SIDD train={len(tr)} test={test_desc}")
            if need_train and tr:
                tr, held_val = split_holdout(tr, max(1, cfg.val_images // len(tasks)), cfg.seed)
                val_pool.extend(held_val)
                tr = precrop_large(tr, os.path.join(resolve_data_root(cfg), "cache_sidd_tiles"))
                td.train.append(TrainCropDataset(tr, patch0, t))
                continue
        elif t == "defocus":
            mode = cfg.dpdd_mode if cfg.task == "defocus" else "single"
            root = locate(cfg, "dpdd", need_train) or locate(cfg, "dpdd", False)
            tr = dpdd_samples(root, "train", mode) if (root and need_train) else []
            te = dpdd_samples(root, "test", mode) if root else []
            if te:
                td.tests["DPDD"] = EvalDataset(_cap(te, cfg.max_test_images), "DPDD")
            print(f"  DPDD ({mode}) train={len(tr)} test={len(te)}")
        else:
            raise ValueError(f"unknown task {t}")
        if need_train and tr:
            n_val = max(1, cfg.val_images // len(tasks))
            tr, va = split_holdout(tr, n_val, cfg.seed)
            val_pool.extend(va)
            td.train.append(TrainCropDataset(tr, patch0, t))
        elif need_train:
            td.notes.append(f"{t}: no training pairs found (download failed or dataset not attached); task skipped for training.")
    if val_pool:
        td.val = EvalDataset(val_pool, "val", center_crop=cfg.val_crop)
    for n in td.notes:
        print("  NOTE:", n)
    return td


# ==============================================================================
# 5. SHARED SIGNAL-PROCESSING PRIMITIVES (all compact-support => image-size invariant)
# ==============================================================================
def safe_pad(x: torch.Tensor, pads: Tuple[int, int, int, int]) -> torch.Tensor:
    """Reflect pad (l, r, t, b), falling back to replicate when the map is smaller than the pad."""
    l, r, t, b = pads
    if l == r == t == b == 0:
        return x
    H, W = x.shape[-2:]
    mode = "reflect" if (max(l, r) < W and max(t, b) < H) else "replicate"
    return F.pad(x, (l, r, t, b), mode=mode)


def footprint_geometry(H: int, W: int, win: int, overlap: bool) -> Tuple[Tuple[int, int, int, int], int, int, int]:
    """Padding so that windows of size `win` with stride win/2 (overlap) or win tile the map and
    every original pixel is covered by a full partition of unity."""
    s = win // 2 if overlap else win
    if overlap:
        t = l = s
        Hp = win + math.ceil(max(H + 2 * s - win, 0) / s) * s
        Wp = win + math.ceil(max(W + 2 * s - win, 0) / s) * s
    else:
        t = l = 0
        Hp, Wp = math.ceil(H / win) * win, math.ceil(W / win) * win
    return (l, Wp - W - l, t, Hp - H - t), Hp, Wp, s


def hann_periodic(n: int) -> torch.Tensor:
    k = torch.arange(n, dtype=torch.float64)
    return (0.5 - 0.5 * torch.cos(2 * math.pi * k / n)).float()


_FOLD_NORM: Dict[Tuple, torch.Tensor] = {}


def fold_normalizer(Hp: int, Wp: int, win: int, stride: int, weight: torch.Tensor, tag: str = "") -> torch.Tensor:
    """Overlap-add normaliser for F.fold; cached per geometry. `tag` names the window type
    (keying on weight values would force a GPU->CPU sync on every call)."""
    key = (Hp, Wp, win, stride, str(weight.device), weight.dtype, tag)
    if key not in _FOLD_NORM:
        if len(_FOLD_NORM) > 64:
            _FOLD_NORM.clear()
        L = ((Hp - win) // stride + 1) * ((Wp - win) // stride + 1)
        w = weight.reshape(1, win * win, 1).expand(1, win * win, L)
        _FOLD_NORM[key] = F.fold(w, (Hp, Wp), win, stride=stride).clamp_min(1e-8)
    return _FOLD_NORM[key]


def gaussian_kernel1d(sigma: float, device=None) -> torch.Tensor:
    r = max(1, int(math.ceil(2.5 * sigma)))
    ax = torch.arange(-r, r + 1, dtype=torch.float64)
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    return (g / g.sum()).float().to(device)


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 1e-3:
        return x
    C = x.shape[1]
    k = gaussian_kernel1d(sigma, x.device).to(x.dtype)
    r = (k.numel() - 1) // 2
    x = safe_pad(x, (r, r, r, r))
    x = F.conv2d(x, k.view(1, 1, 1, -1).expand(C, 1, 1, -1), groups=C)
    return F.conv2d(x, k.view(1, 1, -1, 1).expand(C, 1, -1, 1), groups=C)


class LayerNorm2d(nn.Module):
    """Per-pixel LayerNorm over channels. Unlike v2's GroupNorm(1, C), its statistics do not depend
    on the image size. One fused var_mean pass in fp32; the output keeps the input dtype."""

    def __init__(self, c: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        xf = x.float()
        var, mu = torch.var_mean(xf, dim=1, keepdim=True, correction=0)
        y = (xf - mu) * torch.rsqrt(var + self.eps)
        return (y * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)).to(dt)


def make_norm(kind: str, c: int) -> nn.Module:
    return LayerNorm2d(c) if kind == "ln" else nn.GroupNorm(1, c)


class Capturable(nn.Module):
    """Mixin: modules store detached interpretability tensors only while capture is on."""
    capture: bool = False

    def stash(self, **tensors):
        if self.capture:
            self.last = {k: (v.detach().float().cpu() if torch.is_tensor(v) else v) for k, v in tensors.items()}


def window_partition_geometry(H: int, W: int, win: int, shift: bool) -> Tuple[Tuple[int, int, int, int], int, int]:
    """Pads for non-overlapping win x win windows whose grid is offset by win/2 when `shift`
    (Swin-style alternation, but with reflect padding instead of cyclic roll: no wrap-around mixing
    of opposite image borders)."""
    off = win // 2 if shift else 0
    Hp = math.ceil((H + off) / win) * win
    Wp = math.ceil((W + off) / win) * win
    return (off, Wp - W - off, off, Hp - H - off), Hp, Wp


# ==============================================================================
# 6. NOVEL COMPONENTS
# ==============================================================================
class OrientationField(nn.Module):
    """Multichannel (Di Zenzo) structure tensor -> dominant local orientation theta and coherence
    in [0,1]. Parameter-free and computed without gradients: a geometric prior, not a learned
    offset field, so it cannot collapse the way learned deformable offsets can. Derivatives run in
    the ambient precision; only the 3-channel tensor is smoothed and angled in fp32."""

    def __init__(self, rho: float = 1.5):
        super().__init__()
        sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        self.register_buffer("sobel", torch.stack([sx, sx.t()]).unsqueeze(1), persistent=False)
        self.rho = rho

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, C, H, W = x.shape
        g = F.conv2d(safe_pad(x, (1, 1, 1, 1)), self.sobel.to(x.dtype).repeat(C, 1, 1, 1), groups=C).view(B, C, 2, H, W)
        gx, gy = g[:, :, 0], g[:, :, 1]
        J = torch.stack([(gx * gx).mean(1, dtype=torch.float32), (gy * gy).mean(1, dtype=torch.float32),
                         (gx * gy).mean(1, dtype=torch.float32)], 1)
        with torch.autocast(device_type=device_type_of(x), enabled=False):
            J = gaussian_blur(J, self.rho)
            jxx, jyy, jxy = J[:, 0:1], J[:, 1:2], J[:, 2:3]
            theta = 0.5 * torch.atan2(2 * jxy, jxx - jyy)
            coh = torch.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)
        return theta, coh.clamp(0, 1)


def line_offsets(angle: float, samples: int, dilation: int) -> List[Tuple[int, int]]:
    """Integer (dy, dx) offsets of K samples on a digital (Bresenham-rounded) line through 0."""
    ts = [(i - (samples - 1) / 2.0) * dilation for i in range(samples)]
    return [(int(round(t * math.sin(angle))), int(round(t * math.cos(angle)))) for t in ts]


class OrientationSteeredLineAttention(Capturable):
    """N1 (OSLA), the steerable formulation. Head h attends over K samples on a digital line at the
    fixed angle phi_h = h*pi/H. The heads form a rotation-equivariant fan of basis directions.
    The fan is *steered* per pixel by the structure-tensor orientation theta(x) and coherence c(x),
    as in steerable-filter theory (Freeman & Adelson, 1991):

        w_h(x) = H * softmax_h( kappa * c(x) * cos 2(theta(x) - phi_h) + b_h )

    which re-weights head outputs toward the directions aligned with (or, if kappa < 0, across)
    the local structure. Isotropic regions (c ~ 0) get uniform weights. Motion-blur trajectories
    and rain streaks are oriented line processes: Restormer's MDTA has no spatial or directional
    attention, Stripformer uses only H/V strips, and neighbourhood attention uses isotropic
    windows.

    Speed: samples are integer shifts of padded K/V tensors (plain slicing, no grid_sample with its
    slow scatter backward), computed in the ambient fp16 precision with cosine attention and a
    learnable temperature. Cost is O(HW * K * C)."""

    def __init__(self, dim: int, heads: int, samples: int = 7, dilation: int = 1,
                 steer: bool = True, fan: bool = True, rho: float = 1.5):
        super().__init__()
        self.heads, self.hd, self.K, self.dilation = heads, dim // heads, samples, dilation
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=False)
        self.qkv_dw = nn.Conv2d(dim * 3, dim * 3, 3, padding=1, groups=dim * 3, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.log_temp = nn.Parameter(torch.full((heads,), math.log(5.0)))
        self.rpb = nn.Parameter(torch.zeros(heads, samples))
        nn.init.trunc_normal_(self.rpb, std=0.02)
        angles = [h * math.pi / heads if fan else 0.0 for h in range(heads)]
        self.angles = angles
        self.offsets = [line_offsets(a, samples, dilation) for a in angles]
        self.R = max(1, max(max(abs(dy), abs(dx)) for offs in self.offsets for dy, dx in offs))
        self.register_buffer("phase", torch.tensor(angles, dtype=torch.float32).view(1, heads, 1, 1), persistent=False)
        if steer:  # created only when used (DDP requires every parameter to receive a gradient)
            self.kappa = nn.Parameter(torch.tensor(1.0))
            self.head_bias = nn.Parameter(torch.zeros(1, heads, 1, 1))
        t = (torch.arange(samples, dtype=torch.float32) - (samples - 1) / 2.0).abs() * dilation
        self.register_buffer("t_abs", t.view(1, samples, 1, 1), persistent=False)
        self.orient = OrientationField(rho) if steer else None
        self.extra_macs = 0

    def steering(self, x: torch.Tensor):
        if self.orient is None:
            return None, None, None
        theta, coh = self.orient(x)
        logits = self.kappa * coh * torch.cos(2.0 * (theta - self.phase)) + self.head_bias
        return logits.softmax(1) * self.heads, theta, coh

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h, hd, K, R = self.heads, self.hd, self.K, self.R
        q, k, v = self.qkv_dw(self.qkv(x)).chunk(3, dim=1)
        qn = F.normalize(q.float().view(B, h, hd, H, W), dim=2).to(q.dtype)
        kn = F.normalize(k.float().view(B, h, hd, H, W), dim=2).to(k.dtype)
        kp = safe_pad(kn.reshape(B, C, H, W), (R, R, R, R)).view(B, h, hd, H + 2 * R, W + 2 * R)
        vp = safe_pad(v, (R, R, R, R)).view(B, h, hd, H + 2 * R, W + 2 * R)
        w, theta, coh = self.steering(x)
        scale = self.log_temp.clamp(max=math.log(100.0)).exp()
        outs, attns = [], []
        for j in range(h):
            sl = [(slice(R + dy, R + dy + H), slice(R + dx, R + dx + W)) for dy, dx in self.offsets[j]]
            ks = torch.stack([kp[:, j, :, a, b] for a, b in sl], 1)                 # (B,K,hd,H,W)
            logits = (ks * qn[:, j].unsqueeze(1)).sum(2).float() * scale[j] + self.rpb[j].view(1, K, 1, 1)
            at = logits.softmax(1)                                                  # (B,K,H,W)
            vs = torch.stack([vp[:, j, :, a, b] for a, b in sl], 1)
            o = (vs * at.unsqueeze(2).to(vs.dtype)).sum(1)                          # (B,hd,H,W)
            if w is not None:
                o = o * w[:, j:j + 1].to(o.dtype)
            outs.append(o)
            if self.capture:
                attns.append(at)
        out = torch.cat(outs, 1)
        self.extra_macs = B * H * W * K * C * 2
        if self.capture:
            A = torch.stack(attns, 1)                                               # (B,h,K,H,W)
            self.stash(theta=theta if theta is not None else torch.zeros(B, 1, H, W),
                       coherence=coh if coh is not None else torch.zeros(B, 1, H, W),
                       weights=w if w is not None else torch.ones(B, h, H, W),
                       reach=(A * self.t_abs.unsqueeze(1)).sum(2),
                       entropy=-(A * A.clamp_min(1e-8).log()).sum(2) / math.log(K),
                       angles=torch.tensor(self.angles), offsets=self.offsets)
        return self.proj(out)


class FootprintLockedTransposedAttention(Capturable):
    """N2 (FLTA). Restormer's transposed (channel-covariance) attention, but each C_h x C_h
    attention matrix is estimated on a fixed spatial footprint of win x win pixels. The statistics
    have the same support on 128px training crops and on full-resolution test images, which
    removes Restormer's train/test inconsistency by construction (TLC reports it costs Restormer
    0.65 dB on GoPro).
      mode="shift"   non-overlapping windows via reshape; the grid is offset by win/2 on alternate
                     blocks (fast default)
      mode="fixed"   same, no offset (ablation)
      mode="overlap" 50%-overlap windows blended by a periodic-Hann partition of unity (seamless,
                     about 4x the cost; ablation)
    `global_mode=True` is Restormer's MDTA itself and serves as the ablation baseline."""

    def __init__(self, dim: int, heads: int, window: int = 16, mode: str = "shift", shift: bool = False,
                 global_mode: bool = False):
        super().__init__()
        self.heads, self.hd, self.window, self.global_mode = heads, dim // heads, window, global_mode
        self.mode, self.shift = mode, (shift and mode == "shift")
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=False)
        self.qkv_dw = nn.Conv2d(dim * 3, dim * 3, 3, padding=1, groups=dim * 3, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.temperature = nn.Parameter(torch.ones(1, heads, 1, 1))
        w1 = hann_periodic(window)
        self.register_buffer("blend", torch.outer(w1, w1).reshape(-1), persistent=False)

    def _attend(self, q, k, v, temp):
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        attn = ((q @ k.transpose(-2, -1)) * temp).softmax(-1)
        return attn @ v, attn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h, hd = self.heads, self.hd
        qkv = self.qkv_dw(self.qkv(x))
        if self.global_mode:  # Restormer MDTA
            q, k, v = (t.reshape(B, h, hd, H * W) for t in qkv.chunk(3, dim=1))
            out, attn = self._attend(q, k, v, self.temperature)
            if self.capture:
                ent = -(attn * attn.clamp_min(1e-8).log()).sum(-1).mean((1, 2)) / math.log(max(hd, 2))
                self.stash(entropy=ent.view(B, 1, 1).expand(B, 2, 2))
            return self.proj(out.reshape(B, C, H, W))
        w = self.window
        if self.mode == "overlap":
            pads, Hp, Wp, s = footprint_geometry(H, W, w, True)
            cols = F.unfold(safe_pad(qkv, pads), w, stride=s)                   # (B, 3C*w*w, L)
            L = cols.shape[-1]
            cols = cols.view(B, 3, h, hd, w * w, L).permute(0, 5, 1, 2, 3, 4)   # (B,L,3,h,hd,w*w)
            out, attn = self._attend(cols[:, :, 0], cols[:, :, 1], cols[:, :, 2], self.temperature.view(1, 1, h, 1, 1))
            blend = self.blend.to(out.dtype)
            out = (out * blend).permute(0, 2, 3, 4, 1).reshape(B, C * w * w, L)
            out = F.fold(out, (Hp, Wp), w, stride=s) / fold_normalizer(Hp, Wp, w, s, blend, "flta_hann").to(out.dtype)
            out = out[..., pads[2]:pads[2] + H, pads[0]:pads[0] + W]
            grid = ((Hp - w) // s + 1, (Wp - w) // s + 1)
        else:
            pads, Hp, Wp = window_partition_geometry(H, W, w, self.shift)
            nH, nW = Hp // w, Wp // w
            t = safe_pad(qkv, pads).view(B, 3, h, hd, nH, w, nW, w).permute(1, 0, 4, 6, 2, 3, 5, 7)
            t = t.reshape(3, B, nH * nW, h, hd, w * w)
            out, attn = self._attend(t[0], t[1], t[2], self.temperature.view(1, 1, h, 1, 1))  # (B,L,h,hd,w*w)
            out = out.view(B, nH, nW, h, hd, w, w).permute(0, 3, 4, 1, 5, 2, 6).reshape(B, C, Hp, Wp)
            out = out[..., pads[2]:pads[2] + H, pads[0]:pads[0] + W]
            grid = (nH, nW)
        if self.capture:
            ent = -(attn * attn.clamp_min(1e-8).log()).sum(-1).mean((2, 3)) / math.log(max(hd, 2))
            self.stash(entropy=ent.view(B, *grid))
        return self.proj(out)


class STFTWienerGate(Capturable):
    """N3 core: short-time 2D Fourier filtering with a scale-invariant, content-adaptive Wiener gain
    for each channel, frequency and patch:

        G = |X|^2 / (|X|^2 + lambda_cf * E_patch,c) * exp(beta_cf),   DC passes with exp(beta)

    where E is the patch's AC energy. G is invariant to feature scaling and bounded. The boost
    exp(beta_cf) lets the gate re-amplify frequency bands that blur attenuated, which a pure Wiener
    denoiser (G <= 1) cannot do. The spectrogram is the non-negative member of Cohen's class, a
    valid PSD unlike v2's squared pseudo-WVD.
      mode="shift"   P x P patches via reshape (rectangular window, perfect reconstruction at unit
                     gain); the patch grid is offset by P/2 on alternate blocks, so block seams never
                     line up across depth (fast default)
      mode="fixed"   same, no offset
      mode="overlap" sqrt-Hann WOLA with 50% overlap (seamless, about 4x the cost; ablation)
    adaptive=False gives static spectral weights. adaptive=False with mode="fixed" is the
    FFTformer-DFFN-style ablation (closest prior art). The FFT runs in fp32 because ComplexHalf is
    experimental and was a NaN source in v2; everything outside the gate stays fp16."""

    def __init__(self, channels: int, patch: int = 8, adaptive: bool = True, mode: str = "shift", shift: bool = False):
        super().__init__()
        self.P, self.adaptive, self.mode, self.shift = patch, adaptive, mode, (shift and mode == "shift")
        P, Pf = patch, patch // 2 + 1
        w1 = hann_periodic(P).sqrt() if mode == "overlap" else torch.ones(P)
        self.register_buffer("win", torch.outer(w1, w1), persistent=False)
        # lambda=0.01 -> near-identity at init (0.1 acted as a strong low-pass prior)
        if adaptive:
            self.lam_raw = nn.Parameter(torch.full((channels, P, Pf), math.log(math.expm1(0.01))))
        self.beta = nn.Parameter(torch.zeros(channels, P, Pf))
        dc = torch.zeros(P, Pf)
        dc[0, 0] = 1.0
        self.register_buffer("dc_mask", dc, persistent=False)
        fy = torch.fft.fftfreq(P).abs().view(P, 1)
        fx = torch.fft.rfftfreq(P).view(1, Pf)
        self.register_buffer("radius", (torch.sqrt(fx ** 2 + fy ** 2) / math.sqrt(0.5)).clamp(max=1.0), persistent=False)
        self.extra_macs = 0

    def _gain(self, X: torch.Tensor, shape) -> torch.Tensor:
        """X: complex (..., C, ..., P, Pf) with frequency in the last two dims; shape broadcasts params."""
        P = self.P
        gain = self.beta.clamp(-4.0, 4.0).exp().view(shape)
        if not self.adaptive:
            return gain
        pw = X.real ** 2 + X.imag ** 2
        dcm = self.dc_mask
        E = (pw * (1.0 - dcm)).sum((-2, -1), keepdim=True) / (P * (P // 2 + 1) - 1) + 1e-8
        G = pw / (pw + F.softplus(self.lam_raw).view(shape) * E)
        return (G * (1.0 - dcm) + dcm) * gain

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        P, Pf = self.P, self.P // 2 + 1
        with torch.autocast(device_type=device_type_of(x), enabled=False):
            x = x.float()
            B, C, H, W = x.shape
            if self.mode == "overlap":
                pads, Hp, Wp, s = footprint_geometry(H, W, P, True)
                cols = F.unfold(safe_pad(x, pads), P, stride=s)                 # (B, C*P*P, L)
                L = cols.shape[-1]
                patches = (cols.view(B, C, P, P, L) * self.win.view(1, 1, P, P, 1)).permute(0, 1, 4, 2, 3)
                X = torch.fft.rfft2(patches, dim=(-2, -1))                       # (B,C,L,P,Pf)
                gain = self._gain(X, (1, C, 1, P, Pf))
                y = torch.fft.irfft2(X * gain, s=(P, P), dim=(-2, -1)) * self.win.view(1, 1, 1, P, P)
                y = F.fold(y.permute(0, 1, 3, 4, 2).reshape(B, C * P * P, L), (Hp, Wp), P, stride=s)
                y = y / fold_normalizer(Hp, Wp, P, s, self.win.reshape(-1) ** 2, "stft_sqrthann")
                grid = ((Hp - P) // s + 1, (Wp - P) // s + 1)
            else:
                pads, Hp, Wp = window_partition_geometry(H, W, P, self.shift)
                nH, nW = Hp // P, Wp // P
                patches = safe_pad(x, pads).view(B, C, nH, P, nW, P).permute(0, 1, 2, 4, 3, 5)
                X = torch.fft.rfft2(patches, dim=(-2, -1))                       # (B,C,nH,nW,P,Pf)
                gain = self._gain(X, (1, C, 1, 1, P, Pf))
                y = torch.fft.irfft2(X * gain, s=(P, P), dim=(-2, -1))
                y = y.permute(0, 1, 2, 4, 3, 5).reshape(B, C, Hp, Wp)
                grid = (nH, nW)
                L = nH * nW
            y = y[..., pads[2]:pads[2] + H, pads[0]:pads[0] + W]
            self.extra_macs = int(B * C * L * (2 * 1.25 * P * P * math.log2(P * P) + 6 * P * Pf))
            if self.capture:
                g = gain.reshape(gain.shape[0], C, -1, P, Pf)
                if g.shape[0] == 1:
                    g = g.expand(B, C, L, P, Pf)
                bands = []
                for lo, hi in ((1e-6, 0.3), (0.3, 0.65), (0.65, 1.01)):
                    m = ((self.radius > lo) & (self.radius <= hi)).float()
                    bands.append(((g * m).sum((-2, -1)) / m.sum()).mean(1).view(B, *grid))
                self.stash(spectrum=g.mean((0, 1, 2)), bands=torch.stack(bands, 1), radius=self.radius)
        return y.to(dt)


class GatedFFN(nn.Module):
    """Restormer's GDFN skeleton. With an STFTWienerGate on the VALUE branch it becomes SW-FFN
    ('dual-domain' gating): a spatial GELU gate times a spectrally Wiener-filtered value."""

    def __init__(self, dim: int, expansion: float = 2.66, spectral: str = "none", patch: int = 8,
                 stft_mode: str = "shift", shift: bool = False):
        super().__init__()
        hidden = int(dim * expansion)
        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=False)
        self.dw = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2, bias=False)
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=False)
        self.spectral = None
        if spectral == "swffn":
            self.spectral = STFTWienerGate(hidden, patch, adaptive=True, mode=stft_mode, shift=shift)
        elif spectral == "swffn_static":
            self.spectral = STFTWienerGate(hidden, patch, adaptive=False, mode=stft_mode, shift=shift)
        elif spectral == "dffn_static":
            self.spectral = STFTWienerGate(hidden, patch, adaptive=False, mode="fixed")

    def forward(self, x):
        g, v = self.dw(self.project_in(x)).chunk(2, dim=1)
        if self.spectral is not None:
            v = self.spectral(v)
        return self.project_out(F.gelu(g) * v)


def gabor_bank(n_orient: int = 4, ksize: int = 7, sigma: float = 1.6, wavelength: float = 4.0) -> torch.Tensor:
    r = ksize // 2
    yy, xx = torch.meshgrid(torch.arange(-r, r + 1, dtype=torch.float64),
                            torch.arange(-r, r + 1, dtype=torch.float64), indexing="ij")
    filt = []
    for i in range(n_orient):
        th = i * math.pi / n_orient
        xr = xx * math.cos(th) + yy * math.sin(th)
        env = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
        re_, im_ = env * torch.cos(2 * math.pi * xr / wavelength), env * torch.sin(2 * math.pi * xr / wavelength)
        re_ = re_ - env * (re_.sum() / env.sum())              # zero DC response
        n = torch.sqrt((re_ ** 2).sum() + (im_ ** 2).sum())
        filt += [re_ / n, im_ / n]
    return torch.stack(filt).float().unsqueeze(1)             # (2*n_orient, 1, k, k)


class QuadratureCoherenceFusion(Capturable):
    """N4 (LQC). Skip gate driven by local magnitude-squared coherence between encoder and decoder
    features. The coherence is measured in a fixed bank of complex Gabor (quadrature) filters at
    n_orient orientations:
        coh_o = |S * (z_e z_d^*)|^2 / (S * |z_e|^2 . S * |z_d|^2)  in [0, 1]
    The bound holds because S is a fixed, non-negative smoothing kernel (Cauchy-Schwarz). v2 used
    a learnable smoother, which can go negative and break the bound, plus whole-row FFTs, which
    make the result depend on image width. Encoder structure whose local phase agrees with what
    the decoder has already reconstructed passes. Incoherent residual degradation in the skip
    path is damped."""

    def __init__(self, channels: int, coh_channels: int = 16, n_orient: int = 4):
        super().__init__()
        r = min(coh_channels, channels)
        self.r, self.no = r, n_orient
        self.pe = nn.Conv2d(channels, r, 1, bias=False)
        self.pd = nn.Conv2d(channels, r, 1, bias=False)
        self.proj_enc = nn.Conv2d(channels, channels, 1, bias=False)
        self.gate = nn.Conv2d(r * n_orient, channels, 1)
        nn.init.normal_(self.gate.weight, std=0.02)
        nn.init.constant_(self.gate.bias, 1.0)                # starts mostly open (~0.73)
        self.register_buffer("bank", gabor_bank(n_orient), persistent=False)
        self.register_buffer("smooth", gaussian_kernel1d(1.5), persistent=False)

    def _quad(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, r, H, W = z.shape
        k = self.bank.shape[-1] // 2
        zz = F.conv2d(safe_pad(z, (k, k, k, k)), self.bank.repeat(r, 1, 1, 1), groups=r)
        zz = zz.view(B, r, self.no, 2, H, W)
        return zz[:, :, :, 0].reshape(B, r * self.no, H, W), zz[:, :, :, 1].reshape(B, r * self.no, H, W)

    def _smooth(self, x: torch.Tensor) -> torch.Tensor:
        C = x.shape[1]
        k = self.smooth
        rr = (k.numel() - 1) // 2
        x = safe_pad(x, (rr, rr, rr, rr))
        x = F.conv2d(x, k.view(1, 1, 1, -1).expand(C, 1, 1, -1), groups=C)
        return F.conv2d(x, k.view(1, 1, -1, 1).expand(C, 1, -1, 1), groups=C)

    def forward(self, dec: torch.Tensor, enc: torch.Tensor) -> torch.Tensor:
        e, d = self.pe(enc), self.pd(dec)
        with torch.autocast(device_type=device_type_of(dec), enabled=False):
            er, ei = self._quad(e.float())
            dr, di = self._quad(d.float())
            cr = self._smooth(er * dr + ei * di)
            ci = self._smooth(ei * dr - er * di)
            pe = self._smooth(er * er + ei * ei)
            pd = self._smooth(dr * dr + di * di)
            coh = ((cr * cr + ci * ci) / (pe * pd + 1e-8)).clamp(0, 1)
        gate = torch.sigmoid(self.gate(coh.to(dec.dtype) - 0.5))
        self.stash(gate=gate.mean(1, keepdim=True), coherence=coh.mean(1, keepdim=True))
        return dec + gate * self.proj_enc(enc)


class FusionAdd(nn.Module):
    def forward(self, dec, enc):
        return dec + enc


class FusionConcat(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.reduce = nn.Conv2d(2 * c, c, 1, bias=False)

    def forward(self, dec, enc):
        return self.reduce(torch.cat([dec, enc], 1))


# ------------------------------------------------------------------------------
# Legacy SINA-Net v2 components, ported unchanged in logic, used only for ablation rows
# ------------------------------------------------------------------------------
def hilbert_analytic_signal(x: torch.Tensor) -> torch.Tensor:
    with torch.autocast(device_type=device_type_of(x), enabled=False):
        x = x.float()
        W = x.shape[-1]
        Xf = torch.fft.fft(x, dim=-1)
        hm = torch.zeros(W, device=x.device)
        hm[0] = 1.0
        if W % 2 == 0:
            hm[1:W // 2] = 2.0
            hm[W // 2] = 1.0
        else:
            hm[1:(W + 1) // 2] = 2.0
        return torch.fft.ifft(Xf * hm, dim=-1)


class LegacySpectralCoherenceGatedFusion(Capturable):
    """v2 skip gate (row/column Hilbert, learnable smoother). Ablation only."""

    def __init__(self, channels: int, smooth_kernel: int = 5, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.proj_enc = nn.Conv2d(channels, channels, 1, bias=False)
        self.smooth = nn.Conv2d(channels, channels, smooth_kernel, padding=smooth_kernel // 2, groups=channels, bias=False)
        with torch.no_grad():
            ax = torch.arange(smooth_kernel).float() - smooth_kernel // 2
            g1 = torch.exp(-ax ** 2 / (2 * (smooth_kernel / 3.0) ** 2))
            g2 = torch.outer(g1, g1)
            self.smooth.weight.copy_((g2 / g2.sum()).expand(channels, 1, smooth_kernel, smooth_kernel).clone())
        self.gate_gain = nn.Parameter(torch.ones(1, channels, 1, 1) * 4.0)
        self.gate_bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def _axis(self, e, d):
        ze, zd = hilbert_analytic_signal(e), hilbert_analytic_signal(d)
        cross = ze * torch.conj(zd)
        cr, ci = self.smooth(cross.real), self.smooth(cross.imag)
        pe = self.smooth(ze.real ** 2 + ze.imag ** 2)
        pd = self.smooth(zd.real ** 2 + zd.imag ** 2)
        return (cr ** 2 + ci ** 2) / (pe * pd + self.eps)

    def forward(self, dec, enc):
        with torch.autocast(device_type=device_type_of(dec), enabled=False):
            e, d = enc.float(), dec.float()
            coh = 0.5 * (self._axis(e, d) + self._axis(e.transpose(-1, -2), d.transpose(-1, -2)).transpose(-1, -2))
            gate = torch.sigmoid(self.gate_gain * (coh.clamp(0, 1) - 0.5) + self.gate_bias)
            out = d + gate * self.proj_enc(e)
        self.stash(gate=gate.mean(1, keepdim=True))
        return out.to(dec.dtype)


class LegacyKLDiNA(Capturable):
    """v2 KL-divergence-guided dilated neighbourhood attention (unfold-based). Ablation only."""

    def __init__(self, dim, heads, kernel_size=7, dilation=1, sigma=0.5, temp_min=0.2, temp_max=3.0):
        super().__init__()
        self.heads, self.hd, self.ks, self.k2, self.dil = heads, dim // heads, kernel_size, kernel_size ** 2, dilation
        self.sigma, self.logk2, self.tmin, self.tmax = sigma, math.log(kernel_size ** 2), temp_min, temp_max
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.rpb = nn.Parameter(torch.zeros(heads, kernel_size, kernel_size))
        nn.init.trunc_normal_(self.rpb, std=0.02)
        self.extra_macs = 0

    def forward(self, x):
        B, C, H, W = x.shape
        pad = (self.ks // 2) * self.dil
        q, k, v = self.qkv(x).chunk(3, 1)
        with torch.autocast(device_type=device_type_of(x), enabled=False):
            q = q.float().view(B, self.heads, self.hd, H * W).transpose(-1, -2)
            ku = F.unfold(k.float(), self.ks, dilation=self.dil, padding=pad).view(B, self.heads, self.hd, self.k2, H * W)
            vu = F.unfold(v.float(), self.ks, dilation=self.dil, padding=pad).view(B, self.heads, self.hd, self.k2, H * W)
            logits = torch.einsum("bhnd,bhdmn->bhnm", q, ku) / math.sqrt(self.hd) + self.rpb.view(self.heads, 1, self.k2)
            p = logits.softmax(-1)
            kl = (p * (p.clamp_min(1e-8).log() + self.logk2)).sum(-1, keepdim=True).clamp_min(0)
            temp = torch.pow(0.5, (kl / self.logk2).clamp(0, 1) / self.sigma).clamp(self.tmin, self.tmax)
            attn = (logits / temp).softmax(-1)
            out = torch.einsum("bhnm,bhdmn->bhdn", attn, vu).reshape(B, C, H, W)
        self.extra_macs = B * self.heads * H * W * self.k2 * self.hd * 2
        return self.proj(out.to(x.dtype))


# ==============================================================================
# 7. BLOCKS + U-NET
# ==============================================================================
class SILVABlock(nn.Module):
    def __init__(self, dim: int, mixer: nn.Module, ffn: nn.Module, norm: str, checkpoint: bool = False):
        super().__init__()
        self.norm1, self.mixer = make_norm(norm, dim), mixer
        self.norm2, self.ffn = make_norm(norm, dim), ffn
        self.checkpoint = checkpoint

    def _body(self, x):
        x = x + self.mixer(self.norm1(x))
        return x + self.ffn(self.norm2(x))

    def forward(self, x):
        if self.checkpoint and self.training and torch.is_grad_enabled() and x.requires_grad:
            return torch.utils.checkpoint.checkpoint(self._body, x, use_reentrant=False)
        return self._body(x)


class LocalBlock(nn.Module):
    """Cheap full-resolution block (depthwise 3x3 + gated pointwise + GDFN)."""

    def __init__(self, dim: int, norm: str = "ln", expansion: float = 2.66):
        super().__init__()
        self.norm1 = make_norm(norm, dim)
        self.dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False)
        self.pw_gate = nn.Conv2d(dim, dim * 2, 1, bias=False)
        self.pw_out = nn.Conv2d(dim, dim, 1, bias=False)
        self.norm2 = make_norm(norm, dim)
        self.ffn = GatedFFN(dim, expansion, "none")

    def forward(self, x):
        g, v = self.pw_gate(self.dw(self.norm1(x))).chunk(2, 1)
        x = x + self.pw_out(F.gelu(g) * v)
        return x + self.ffn(self.norm2(x))


class Downsample(nn.Sequential):
    """conv -> PixelUnshuffle(2): c_in -> c_out (Restormer uses c_out = 2 c_in)."""
    def __init__(self, c_in, c_out):
        assert c_out % 4 == 0
        super().__init__(nn.Conv2d(c_in, c_out // 4, 3, padding=1, bias=False), nn.PixelUnshuffle(2))


class Upsample(nn.Sequential):
    def __init__(self, c_in, c_out):
        super().__init__(nn.Conv2d(c_in, c_out * 4, 3, padding=1, bias=False), nn.PixelShuffle(2))


def mixer_kind_for(cfg: Config, block_idx: int) -> str:
    m = cfg.mixer
    if m == "alternate":
        return "osla" if block_idx % 2 == 0 else "flta"
    if m == "alternate_mdta":
        return "osla" if block_idx % 2 == 0 else "mdta"
    return m


def build_mixer(kind: str, dim: int, level: int, block_idx: int, cfg: Config, shift: bool = False) -> nn.Module:
    heads = cfg.heads[level]
    if kind == "osla":
        h = heads
        while h < 4 and dim % (h * 2) == 0:   # at least 4 orientations in the fan
            h *= 2
        dil = cfg.osla_dilations[(block_idx // 2) % len(cfg.osla_dilations)]
        return OrientationSteeredLineAttention(dim, h, cfg.osla_samples, dil, cfg.osla_steer, cfg.osla_fan, cfg.osla_rho)
    if kind == "flta":
        return FootprintLockedTransposedAttention(dim, heads, cfg.flta_windows[level], cfg.flta_mode, shift)
    if kind == "mdta":
        return FootprintLockedTransposedAttention(dim, heads, global_mode=True)
    if kind == "kl_dina":
        return LegacyKLDiNA(dim, max(heads, 2) if dim % max(heads, 2) == 0 else heads, 7, (1, 2, 4)[block_idx % 3])
    raise ValueError(f"unknown mixer {kind}")


def build_fusion(kind: str, c: int) -> nn.Module:
    return {"lqc": lambda: QuadratureCoherenceFusion(c, coh_channels=8), "add": FusionAdd, "concat": lambda: FusionConcat(c),
            "legacy": lambda: LegacySpectralCoherenceGatedFusion(c)}[kind]()


class SILVANet(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d = list(cfg.dims)
        self.head = nn.Conv2d(cfg.in_channels, d[0], 3, padding=1)

        def level(lv: int, n: int) -> nn.Sequential:
            if lv == 0 and cfg.level0_block == "local":
                return nn.Sequential(*[LocalBlock(d[0], cfg.norm, cfg.ffn_expansion) for _ in range(n)])
            blocks, n_flta = [], 0
            for i in range(n):
                kind = mixer_kind_for(cfg, i)
                mixer = build_mixer(kind, d[lv], lv, i, cfg, shift=(n_flta % 2 == 1))
                n_flta += kind == "flta"
                ffn = GatedFFN(d[lv], cfg.ffn_expansion, cfg.ffn if cfg.ffn != "gdfn" else "none", cfg.stft_patch,
                               cfg.stft_mode, shift=(i % 2 == 1))
                blocks.append(SILVABlock(d[lv], mixer, ffn, cfg.norm, cfg.grad_checkpoint))
            return nn.Sequential(*blocks)

        self.enc0, self.down0 = level(0, cfg.enc_blocks[0]), Downsample(d[0], d[1])
        self.enc1, self.down1 = level(1, cfg.enc_blocks[1]), Downsample(d[1], d[2])
        self.enc2, self.down2 = level(2, cfg.enc_blocks[2]), Downsample(d[2], d[3])
        self.bottleneck = level(3, cfg.bottleneck_blocks)
        self.up2, self.fuse2, self.dec2 = Upsample(d[3], d[2]), build_fusion(cfg.skip_fusion, d[2]), level(2, cfg.dec_blocks[0])
        self.up1, self.fuse1, self.dec1 = Upsample(d[2], d[1]), build_fusion(cfg.skip_fusion, d[1]), level(1, cfg.dec_blocks[1])
        self.up0, self.fuse0, self.dec0 = Upsample(d[1], d[0]), build_fusion(cfg.skip_fusion, d[0]), level(0, cfg.dec_blocks[2])
        self.refinement = nn.Sequential(*[LocalBlock(d[0], cfg.norm, cfg.ffn_expansion) for _ in range(cfg.refinement_blocks)])
        self.tail = nn.Conv2d(d[0], cfg.out_channels, 3, padding=1)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)
        self.scale_head = None
        if cfg.uncertainty_head:
            # N5: sees only DETACHED features, so the NLL can never trade PSNR for calibration
            self.scale_head = nn.Sequential(nn.Conv2d(d[0] + 6, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 1, 3, padding=1))
            nn.init.zeros_(self.scale_head[-1].weight)
            nn.init.constant_(self.scale_head[-1].bias, math.log(0.02))

    def set_capture(self, on: bool):
        for m in self.modules():
            if isinstance(m, Capturable):
                m.capture = on
                if not on and hasattr(m, "last"):
                    del m.last

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        H, W = x.shape[-2:]
        ph, pw = (8 - H % 8) % 8, (8 - W % 8) % 8
        xp = safe_pad(x, (0, pw, 0, ph))
        base = xp if xp.shape[1] == 3 else 0.5 * (xp[:, :3] + xp[:, 3:6])
        e0 = self.enc0(self.head(xp))
        e1 = self.enc1(self.down0(e0))
        e2 = self.enc2(self.down1(e1))
        b = self.bottleneck(self.down2(e2))
        d2 = self.dec2(self.fuse2(self.up2(b), e2))
        d1 = self.dec1(self.fuse1(self.up1(d2), e1))
        d0 = self.dec0(self.fuse0(self.up0(d1), e0))
        feat = self.refinement(d0)
        out = self.tail(feat) + base
        aux: Dict[str, torch.Tensor] = {}
        if self.scale_head is not None:
            aux["log_b"] = self.scale_head(torch.cat([feat.detach(), out.detach(), base], 1)).clamp(-9.0, 1.0)[..., :H, :W]
        out = out[..., :H, :W]
        return (out, aux) if return_aux else out


# ==============================================================================
# 8. LOSS (PSNR-oriented: Charbonnier + orthonormal FFT L1; detached Laplace NLL for the scale head)
# ==============================================================================
class RestorationLoss(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.lpips = None
        if cfg.lambda_lpips > 0:
            if pyiqa is None:
                warnings.warn("lambda_lpips > 0 but pyiqa is not installed; LPIPS term disabled.")
            else:
                self.lpips = pyiqa.create_metric("lpips", device=cfg.device, as_loss=True)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, aux: Dict[str, torch.Tensor]):
        cfg = self.cfg
        with torch.autocast(device_type=device_type_of(pred), enabled=False):
            p, t = pred.float(), target.float()
            diff = p - t
            l_char = torch.sqrt(diff * diff + cfg.charbonnier_eps ** 2).mean()
            total = l_char
            logs = {"char": float(l_char.detach())}
            if cfg.lambda_fft > 0:
                fd = torch.fft.rfft2(p, norm="ortho") - torch.fft.rfft2(t, norm="ortho")
                l_fft = (fd.real.abs() + fd.imag.abs()).mean()
                total = total + cfg.lambda_fft * l_fft
                logs["fft"] = float(l_fft.detach())
            if self.lpips is not None:
                l_lp = self.lpips(p.clamp(0, 1), t.clamp(0, 1)).mean()
                total = total + cfg.lambda_lpips * l_lp
                logs["lpips"] = float(l_lp.detach())
            if "log_b" in aux and cfg.lambda_nll > 0:
                lb = aux["log_b"].float()
                r = diff.detach().abs().mean(1, keepdim=True)
                nll = (r * torch.exp(-lb) + lb).mean()
                total = total + cfg.lambda_nll * nll
                logs["nll"] = float(nll.detach())
        return total, logs


# ==============================================================================
# 9. INFERENCE: full image, OOM-safe tiling, precision-weighted x8 self-ensemble
# ==============================================================================
def _ramp_window(n: int, overlap: int, lo_edge: bool, hi_edge: bool, device) -> torch.Tensor:
    w = torch.ones(n, device=device)
    o = min(overlap, n // 2)
    if o > 0:
        r = 0.5 - 0.5 * torch.cos(math.pi * (torch.arange(o, device=device, dtype=torch.float32) + 0.5) / o)
        if not lo_edge:
            w[:o] = r
        if not hi_edge:
            w[-o:] = r.flip(0)
    return w


def _starts(n: int, tile: int, stride: int) -> List[int]:
    if n <= tile:
        return [0]
    s = list(range(0, n - tile + 1, stride))
    if s[-1] + tile < n:
        s.append(n - tile)
    return s


@torch.no_grad()
def forward_tiled(model: nn.Module, x: torch.Tensor, tile: int, overlap: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    B, _, H, W = x.shape
    tile = max(32, (tile // 8) * 8)
    overlap = min(overlap, tile // 2)
    stride = tile - overlap
    out = torch.zeros(B, 3, H, W, device=x.device)
    lb = torch.zeros(B, 1, H, W, device=x.device)
    wsum = torch.zeros(1, 1, H, W, device=x.device)
    has_b = False
    ys, xs = _starts(H, tile, stride), _starts(W, tile, stride)
    for y in ys:
        for x0 in xs:
            th, tw = min(tile, H), min(tile, W)
            o, aux = model(x[..., y:y + th, x0:x0 + tw], return_aux=True)
            wy = _ramp_window(th, overlap, y == 0, y + th >= H, x.device)
            wx = _ramp_window(tw, overlap, x0 == 0, x0 + tw >= W, x.device)
            w = torch.outer(wy, wx).view(1, 1, th, tw)
            out[..., y:y + th, x0:x0 + tw] += o.float() * w
            if "log_b" in aux:
                has_b = True
                lb[..., y:y + th, x0:x0 + tw] += aux["log_b"].float() * w
            wsum[..., y:y + th, x0:x0 + tw] += w
    aux_out = {"log_b": lb / wsum} if has_b else {}
    return out / wsum, aux_out


def _is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


@torch.no_grad()
def restore(model: nn.Module, x: torch.Tensor, cfg: Config, tile: Optional[int] = None,
            overlap: Optional[int] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    use_amp, dt = amp_settings(cfg)
    tile = cfg.tile if tile is None else tile
    overlap = cfg.tile_overlap if overlap is None else overlap
    H, W = x.shape[-2:]
    with torch.autocast(device_type=device_type_of(x), dtype=dt, enabled=use_amp):
        try:
            if tile and (H > tile or W > tile):
                out, aux = forward_tiled(model, x, tile, overlap)
            else:
                out, aux = model(x, return_aux=True)
        except RuntimeError as e:
            if not _is_oom(e):
                raise
            torch.cuda.empty_cache()
            t2 = (tile // 2) if tile else 512
            print(f"  OOM at {H}x{W} (tile={tile}); retrying with tile={t2}")
            return restore(model, x, cfg, tile=t2, overlap=min(overlap, t2 // 4))
    return out.float(), {k: v.float() for k, v in aux.items()}


def dihedral_t(x: torch.Tensor, k: int) -> torch.Tensor:
    x = torch.rot90(x, k % 4, dims=(-2, -1))
    return x.flip(-1) if k >= 4 else x


def inv_dihedral_t(x: torch.Tensor, k: int) -> torch.Tensor:
    if k >= 4:
        x = x.flip(-1)
    return torch.rot90(x, -(k % 4), dims=(-2, -1))


@torch.no_grad()
def restore_tta(model: nn.Module, x: torch.Tensor, cfg: Config) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """N5 add-on: x8 dihedral self-ensemble with per-pixel precision weights w = b^-2 from the
    scale head (a product-of-experts fusion) instead of a uniform mean."""
    num, den, mean = 0.0, 0.0, 0.0
    for k in range(8):
        o, aux = restore(model, dihedral_t(x, k), cfg)
        o = inv_dihedral_t(o, k)
        mean = mean + o / 8.0
        if "log_b" in aux:
            w = torch.exp(-2.0 * inv_dihedral_t(aux["log_b"], k))
            num, den = num + w * o, den + w
    if isinstance(den, float):
        return mean, {}
    return num / den, {"log_b": -0.5 * torch.log(den / 8.0), "uniform_mean": mean}


# ==============================================================================
# 10. EMA + TRAINER (iteration-based cosine schedule, progressive patches, safe resume)
# ==============================================================================
def dist_env() -> Tuple[int, int, int]:
    """(rank, world_size, local_rank) from torchrun / spawn environment variables."""
    return int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("LOCAL_RANK", 0))


def is_dist() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def setup_distributed(cfg: Config) -> Config:
    rank, world, local = dist_env()
    if world <= 1:
        return cfg
    use_cuda = cfg.device.startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local)
        cfg = dataclasses.replace(cfg, device=f"cuda:{local}")
    if not is_dist():
        import datetime
        torch.distributed.init_process_group("nccl" if use_cuda else "gloo", timeout=datetime.timedelta(minutes=90))
    return cfg


def teardown_distributed():
    if is_dist():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def _ddp_entry(local_rank: int, world: int, cfg_dict: Dict[str, Any], port: int):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(local_rank),
                      WORLD_SIZE=str(world), LOCAL_RANK=str(local_rank), SILVANET_DATA_READY="1")
    run(Config(**cfg_dict))


def maybe_spawn_ddp(cfg: Config) -> bool:
    """Hand training to one DDP process per GPU. True means the workers did the whole run (rank 0
    also evaluated and wrote the report)."""
    if cfg.mode not in ("full", "train", "ablate") or cfg.multi_gpu in ("off", "dp"):
        return False
    if dist_env()[1] > 1 or not (cfg.device.startswith("cuda") and torch.cuda.device_count() > 1):
        return False
    main_mod = sys.modules.get("__main__")
    n = torch.cuda.device_count()
    if _ddp_entry.__module__ == "__main__" and not getattr(main_mod, "__file__", None):
        # Code pasted into a notebook cell: workers cannot import it, so write the cell's source to a
        # file and start it with torchrun (DataParallel only if the source cannot be recovered).
        src = notebook_source()
        if src is None:
            print("multi-GPU: notebook source not recoverable -> DataParallel (slower). For full DDP speed run:\n"
                  "  %%writefile silvanet.py  (paste the code)  then  !python silvanet.py --mode full ...")
            return False
        path = os.path.join(ensure_dir(cfg.work_dir), "_silvanet_launch.py")
        with open(path, "w") as fh:
            fh.write(src)
        launch_torchrun(path, cfg, n)
        return True
    print(f"multi-GPU: launching DistributedDataParallel on {n} GPUs (global batch is split across GPUs)")
    print(f"multi-GPU: launching DistributedDataParallel on {n} GPUs (global batch is split across GPUs)")
    torch.multiprocessing.spawn(_ddp_entry, args=(n, asdict(cfg), cfg.ddp_port), nprocs=n, join=True)
    return True


def notebook_source() -> Optional[str]:
    """Full source of this module when it was pasted into a notebook cell (IPython keeps each cell's
    code in linecache), or the file it was loaded from."""
    import inspect
    import linecache
    try:
        f = inspect.getsourcefile(_ddp_entry) or inspect.getfile(_ddp_entry)
    except (TypeError, OSError):
        return None
    if f and os.path.isfile(f):
        with open(f) as fh:
            src = fh.read()
    else:
        src = "".join(linecache.getlines(f)) if f else ""
    if "class SILVANet" not in src or "def maybe_spawn_ddp" not in src:
        return None
    if 'if __name__ == "__main__"' not in src:
        src += '\n\nif __name__ == "__main__":\n    main()\n'
    return src


def launch_torchrun(script: str, cfg: Config, nproc: int):
    """Run `script` under torchrun with this exact configuration; stream its output here."""
    import subprocess
    cfg_path = os.path.join(ensure_dir(cfg.run_dir), "launch_config.json")
    save_json(asdict(cfg), cfg_path)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}",
           script, "--config_json", cfg_path]
    env = dict(os.environ, SILVANET_DATA_READY="1", PYTHONUNBUFFERED="1")
    print(f"multi-GPU: launching DistributedDataParallel on {nproc} GPUs via torchrun ({os.path.basename(script)})")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
    except KeyboardInterrupt:  # forwards the interrupt: workers save a checkpoint (SIGTERM handler)
        proc.terminate()
        proc.wait()
        raise
    if proc.wait() != 0:
        raise RuntimeError(f"torchrun exited with code {proc.returncode} (see the log above)")


def set_block_checkpointing(model: nn.Module, on: bool):
    for m in model.modules():
        if isinstance(m, SILVABlock):
            m.checkpoint = on


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float):
        self.decay, self.updates = decay, 0
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        msd = model.state_dict()
        for k, v in self.shadow.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


def load_best(model: nn.Module, run_dir: str) -> str:
    for fname, key in (("best_ema.pth", "model"), ("latest.pth", "ema"), ("latest.pth", "model")):
        p = os.path.join(run_dir, fname)
        if not os.path.exists(p):
            continue
        try:
            sd = torch.load(p, map_location="cpu", weights_only=False)[key]
            model.load_state_dict(sd, strict=True)
            print(f"Loaded weights: {p} [{key}]")
            return f"{fname}:{key}"
        except Exception as e:  # architecture changed between runs
            print(f"  could not load {p}[{key}]: {str(e)[:160]}")
    print("No checkpoint loaded (evaluating current weights).")
    return "none"


def search_max_batch(fits, cap: int) -> int:
    """Largest b <= cap with fits(b) True (doubling, then binary search). 0 if even b=1 fails."""
    good, b = 0, 1
    while b <= cap and fits(b):
        good, b = b, b * 2
    lo, hi = good, min(b, cap + 1)          # fits(lo) True (or lo=0); hi fails or exceeds cap
    while lo and hi - lo > 1:
        mid = (lo + hi) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid
    return lo


class Trainer:
    """Iteration-based trainer with:
      * auto batch size: the largest batch that fits each GPU at every progressive patch size
        (measured with real forward+backward passes, minus a safety margin),
      * multi-crop loading: each decoded frame yields several crops (PNG decoding of 1280x720 frames,
        not the GPU, limits large batches on Kaggle's 4 CPUs),
      * time budget: the cosine schedule is shrunk to finish inside the session (`fit`), or training
        pauses at the budget and resumes next session (`pause`),
      * checkpoint management: latest.pth (every ckpt_every iters and every save_every_minutes),
        numbered ckpt_XXXXXXX.pth every save_every iters (last keep_last kept), best_ema.pth,
        checkpoints.json manifest, save on interrupt/SIGTERM, auto-resume (also from an attached
        Kaggle output dataset) with fallback to an older checkpoint if the newest is corrupt."""

    def __init__(self, cfg: Config, model: nn.Module, data: TaskData, run_dir: str):
        self.cfg, self.model, self.data, self.run_dir = cfg, model, data, ensure_dir(run_dir)
        self.dev = torch.device(cfg.device)
        # The detached uncertainty head is clipped separately: its NLL gradients must not eat the
        # global clip budget (0.01) of the restoration network.
        head = set(id(p) for p in (model.scale_head.parameters() if getattr(model, "scale_head", None) is not None else []))
        self.main_params = [p for p in model.parameters() if id(p) not in head]
        self.head_params = [p for p in model.parameters() if id(p) in head]
        self.opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), weight_decay=cfg.weight_decay)
        self.use_amp, self.amp_dtype = amp_settings(cfg)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp and self.amp_dtype == torch.float16)
        self.ema = ModelEMA(model, cfg.ema_decay)
        self.criterion = RestorationLoss(cfg)
        self.it, self.best = 0, -float("inf")
        self.total_iters = cfg.total_iters          # may be shrunk by the time budget; saved in checkpoints
        self.batch_plan: Dict[str, int] = {}        # patch -> global batch (auto batch size)
        self.history: Dict[str, List[Dict[str, float]]] = {"train": [], "val": []}
        self.manifest: List[Dict[str, Any]] = load_json(os.path.join(self.run_dir, "checkpoints.json"), []) or []
        self.rank, self.world, self.local = dist_env()
        self.dist = is_dist() and self.world > 1
        self.is_main = self.rank == 0
        self.session_t0 = self.last_save_t = time.time()
        self.stop_requested = False
        self.paused = False
        if cfg.resume:
            self._resume()
        # ---- multi-GPU wrapping (after resume so every rank starts from the same state)
        self.train_model, self.mode = model, "single"
        if self.dist:
            self.train_model = nn.parallel.DistributedDataParallel(
                model, device_ids=[self.local] if self.dev.type == "cuda" else None, broadcast_buffers=False,
                find_unused_parameters=bool(cfg.uncertainty_head and cfg.lambda_nll <= 0))
            self.mode = f"DDP x{self.world}"
        elif self.dev.type == "cuda" and torch.cuda.device_count() > 1 and cfg.multi_gpu in ("auto", "dp"):
            self.train_model = nn.DataParallel(model)
            self.mode = f"DataParallel x{torch.cuda.device_count()}"
        self.n_gpu = self.world if self.dist else (torch.cuda.device_count() if self.mode.startswith("DataParallel") else 1)
        if cfg.compile:
            try:
                self.train_model = torch.compile(self.train_model)
                self.mode += "+compile"
            except Exception as e:
                print(f"  torch.compile unavailable ({str(e)[:120]}); continuing eager.")

    # ---- schedule ----
    def warmup(self) -> int:
        return min(self.cfg.warmup_iters, max(1, self.total_iters // 10))

    def lr_at(self, it: int) -> float:
        c, wu = self.cfg, self.warmup()
        if it < wu:
            return c.lr * (it + 1) / wu
        prog = (it - wu) / max(1, self.total_iters - wu)
        return c.min_lr + 0.5 * (c.lr - c.min_lr) * (1 + math.cos(math.pi * min(1.0, prog)))

    def stage_at(self, it: int) -> Tuple[int, int, int, int]:
        fr = [f for f, _, _ in self.cfg.progressive]
        tot = sum(fr)
        for i, (f, p, b) in enumerate(self.cfg.progressive):
            end = int(round(self.total_iters * sum(fr[: i + 1]) / tot))
            if it < end or i == len(fr) - 1:
                return i, p, b, max(end, it + 1)
        raise RuntimeError

    # ---- batch size ----
    def _probe_per_gpu(self, patch: int) -> Optional[int]:
        """Largest per-GPU batch whose real forward+backward fits in memory at this patch size."""
        if self.dev.type != "cuda" or self.cfg.batch_mode != "auto":
            return None
        m = self.model
        m.train()

        def fits(b: int) -> bool:
            failed = False
            try:
                x = torch.rand(b, self.cfg.in_channels, patch, patch, device=self.dev)
                y = torch.rand(b, 3, patch, patch, device=self.dev)
                with torch.autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                    pred, aux = m(x, return_aux=True)
                loss, _ = self.criterion(pred, y, aux)
                loss.backward()
                del x, y, pred, aux, loss
            except RuntimeError as e:
                if not _is_oom(e):
                    raise
                failed = True
            m.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            return not failed

        best = search_max_batch(fits, self.cfg.max_batch_per_gpu)
        per = max(1, int(best * self.cfg.auto_batch_margin)) if best else 1
        if self.dist:  # identical GPUs, but take the minimum so every rank uses the same batch
            t = torch.tensor([per], device=self.dev)
            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN)
            per = int(t.item())
        return per

    def global_batch(self, patch: int, cfg_batch: int) -> int:
        key = str(patch)
        if key not in self.batch_plan:
            per = self._probe_per_gpu(patch)
            self.batch_plan[key] = cfg_batch if per is None else per * self.n_gpu
            if self.is_main and per is not None:
                print(f"  auto batch @ patch {patch}: {per}/GPU x {self.n_gpu} GPU = global {self.batch_plan[key]} "
                      f"(configured {cfg_batch}; margin {self.cfg.auto_batch_margin})")
        return self.batch_plan[key]

    def crops_per_image(self, per_rank_batch: int) -> int:
        k = self.cfg.crops_per_image
        if k <= 0:  # auto: decode each frame once, cut several crops (keeps 4 CPU cores ahead of the GPUs)
            k = 4 if per_rank_batch >= 16 else (2 if per_rank_batch >= 8 else 1)
        while per_rank_batch % k:
            k -= 1
        return max(1, k)

    def _loader(self, patch: int, batch: int, n_iters: int, seed: int) -> Tuple[DataLoader, int]:
        if self.dist:  # the global batch is split across ranks
            batch = max(1, batch // self.world)
            seed = seed + 7919 * self.rank
        k = self.crops_per_image(batch)
        for ds in self.data.train:
            ds.patch, ds.crops = patch, k
        concat = torch.utils.data.ConcatDataset(self.data.train)
        sampler = BalancedInfiniteSampler([len(d) for d in self.data.train], n_iters * (batch // k), seed)
        workers = max(1, self.cfg.num_workers // self.world) if (self.dist and self.cfg.num_workers > 0) else self.cfg.num_workers
        kw = dict(num_workers=workers, pin_memory=self.dev.type == "cuda", drop_last=True,
                  persistent_workers=workers > 0)
        if workers > 0:
            kw["prefetch_factor"] = 4
        return DataLoader(concat, batch_size=batch // k, sampler=sampler, **kw), k

    # ---- time budget ----
    def _fit_budget(self, rate: float) -> bool:
        """Shrink total_iters so training ends within the session budget. True if it changed."""
        c = self.cfg
        if c.time_budget_hours <= 0 or c.budget_mode != "fit" or rate <= 0:
            return False
        left = c.time_budget_hours * 3600 * 0.95 - (time.time() - self.session_t0)
        fit = self.it + int(rate * max(0.0, left))
        if fit >= self.total_iters:
            return False
        if self.dist:  # identical decision on every rank
            t = torch.tensor([fit], device=self.dev)
            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN)
            fit = int(t.item())
        old, self.total_iters = self.total_iters, max(self.it + 1, fit)
        if self.is_main:
            print(f"  time budget {c.time_budget_hours:.1f} h at {rate:.2f} it/s: schedule shortened "
                  f"{old} -> {self.total_iters} iterations (LR cosine and progressive stages rescaled)")
        return True

    def _over_budget(self) -> bool:
        c = self.cfg
        return c.time_budget_hours > 0 and c.budget_mode == "pause" and \
            time.time() - self.session_t0 > c.time_budget_hours * 3600 * 0.97

    # ---- checkpoints ----
    def _state(self) -> Dict[str, Any]:
        return {"model": self.model.state_dict(), "ema": self.ema.shadow.state_dict(), "ema_updates": self.ema.updates,
                "opt": self.opt.state_dict(), "scaler": self.scaler.state_dict(), "iter": self.it, "best": self.best,
                "total_iters": self.total_iters, "batch_plan": self.batch_plan, "history": self.history,
                "config": asdict(self.cfg), "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}

    def _atomic_save(self, obj: Any, path: str) -> bool:
        try:
            torch.save(obj, path + ".tmp")
            os.replace(path + ".tmp", path)
            return True
        except OSError as e:
            print(f"  WARNING: could not save {path}: {e}")
            return False

    def _save(self, name: str, ema_only: bool = False, val: Optional[float] = None):
        """Kept for callers: best_ema.pth (EMA weights only) or a full training state."""
        if not self.is_main:
            return
        path = os.path.join(self.run_dir, name)
        if ema_only:
            self._atomic_save({"model": self.ema.shadow.state_dict(), "iter": self.it, "val_psnr": val,
                               "config": asdict(self.cfg)}, path)
        else:
            self._atomic_save(self._state(), path)

    def checkpoint(self, reason: str):
        """reason: 'interval' | 'time' | 'step' | 'interrupt' | 'final'. Writes latest.pth; 'step' and 'final'
        also keep a numbered copy (rotated to keep_last) and every save updates checkpoints.json."""
        if not self.is_main:
            return
        latest = os.path.join(self.run_dir, "latest.pth")
        if not self._atomic_save(self._state(), latest):
            return
        self.last_save_t = time.time()
        entry = dict(iter=self.it, reason=reason, file="latest.pth", time=time.strftime("%Y-%m-%d %H:%M:%S"),
                     lr=self.lr_at(self.it), best_val=self.best if self.best > -float("inf") else None,
                     total_iters=self.total_iters)
        if reason in ("step", "final"):
            name = f"ckpt_{self.it:07d}.pth"
            try:
                shutil.copy2(latest, os.path.join(self.run_dir, name))
                entry["file"] = name
            except OSError as e:
                print(f"  WARNING: could not write {name}: {e}")
            numbered = sorted(glob.glob(os.path.join(self.run_dir, "ckpt_*.pth")))
            for old in numbered[: max(0, len(numbered) - self.cfg.keep_last)]:
                try:
                    os.remove(old)
                except OSError:
                    pass
        self.manifest.append(entry)
        self.manifest = self.manifest[-200:]
        save_json(self.manifest, os.path.join(self.run_dir, "checkpoints.json"))
        save_json(self.history, os.path.join(self.run_dir, "history.json"))
        if reason in ("step", "final", "interrupt"):
            print(f"  checkpoint [{reason}] iter {self.it} -> {entry['file']}")

    def export_final(self):
        """Small deployable file: EMA weights in fp16 + config."""
        if not self.is_main:
            return
        sd = {k: (v.half() if v.is_floating_point() else v) for k, v in self.ema.shadow.state_dict().items()}
        self._atomic_save({"model_fp16": sd, "iter": self.it, "best_val": self.best, "config": asdict(self.cfg)},
                          os.path.join(self.run_dir, f"{self.cfg.run_name}_final_ema_fp16.pth"))

    def _resume_candidates(self) -> List[str]:
        local = [os.path.join(self.run_dir, "latest.pth")] + \
            sorted(glob.glob(os.path.join(self.run_dir, "ckpt_*.pth")), reverse=True)
        local = [p for p in local if os.path.exists(p)]
        if local:
            return local
        src = self.cfg.resume_from
        found: List[str] = []
        if src and src != "auto":
            if os.path.isdir(src):
                found = [os.path.join(src, "latest.pth")] + sorted(glob.glob(os.path.join(src, "ckpt_*.pth")), reverse=True)
            else:
                found = [src]
        elif src == "auto" and os.path.isdir(self.cfg.kaggle_input_root):
            # previous Kaggle session saved as a notebook output and attached as an input dataset
            for d, _ in dir_index(self.cfg.kaggle_input_root, 8):
                if os.path.basename(d) == self.cfg.run_name and os.path.exists(os.path.join(d, "latest.pth")):
                    found.append(os.path.join(d, "latest.pth"))
                    found += sorted(glob.glob(os.path.join(d, "ckpt_*.pth")), reverse=True)
        return [p for p in found if os.path.exists(p)]

    def _resume(self):
        cands = self._resume_candidates()
        for p in cands:
            if os.path.dirname(os.path.abspath(p)) != os.path.abspath(self.run_dir):
                if self.is_main:  # copy from a read-only Kaggle input into the writable run dir
                    for f in ("best_ema.pth", "history.json", "checkpoints.json"):
                        s = os.path.join(os.path.dirname(p), f)
                        if os.path.exists(s) and not os.path.exists(os.path.join(self.run_dir, f)):
                            shutil.copy2(s, os.path.join(self.run_dir, f))
                    print(f"Resuming from previous session: {p}")
                self.manifest = load_json(os.path.join(os.path.dirname(p), "checkpoints.json"), self.manifest) or self.manifest
            try:
                ck = torch.load(p, map_location="cpu", weights_only=False)
                self.model.load_state_dict(ck["model"])
                self.ema.shadow.load_state_dict(ck["ema"])
                self.ema.updates = ck.get("ema_updates", 0)
                self.opt.load_state_dict(ck["opt"])
                self.scaler.load_state_dict(ck["scaler"])
                self.it, self.best, self.history = ck["iter"], ck["best"], ck["history"]
                prev_cfg_total = ck.get("config", {}).get("total_iters", self.cfg.total_iters)
                if prev_cfg_total == self.cfg.total_iters:   # keep a schedule the time budget shortened
                    self.total_iters = ck.get("total_iters", self.cfg.total_iters)
                self.batch_plan = {str(k): v for k, v in ck.get("batch_plan", {}).items()}
                if self.is_main:
                    print(f"Resumed {p}: iter {self.it}/{self.total_iters}, best val PSNR {self.best:.2f}")
                return
            except Exception as e:
                print(f"  WARNING: could not load {p} ({str(e)[:160]}); trying an older checkpoint")
        if cands:
            print("  WARNING: no loadable checkpoint; training from scratch.")

    # ---- loops ----
    @torch.no_grad()
    def validate(self) -> float:
        if self.data.val is None or len(self.data.val) == 0:
            return float("nan")
        m = self.ema.shadow
        m.eval()
        vals = []
        for deg, clean, _ in DataLoader(self.data.val, batch_size=1, num_workers=min(2, self.cfg.num_workers)):
            out, _ = restore(m, deg.to(self.dev), self.cfg)
            vals.append(float(psnr_t(quantize8(out), clean.to(self.dev))))
        return float(np.mean(vals))

    def _step(self, deg: torch.Tensor, clean: torch.Tensor, lr: float):
        """One optimisation step. Returns (pred, loss, logs) or None when the step was skipped."""
        c = self.cfg
        for g in self.opt.param_groups:
            g["lr"] = lr
        with torch.autocast(device_type=self.dev.type, dtype=self.amp_dtype, enabled=self.use_amp):
            pred, aux = self.train_model(deg, return_aux=True)
        loss, logs = self.criterion(pred, clean, aux)
        self.opt.zero_grad(set_to_none=True)
        finite = torch.isfinite(loss.detach()).float()
        if self.dist:  # every rank must take the same decision, or DDP deadlocks
            torch.distributed.all_reduce(finite, op=torch.distributed.ReduceOp.MIN)
        if finite.item() < 1:
            return None
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.opt)
        if c.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.main_params, c.grad_clip)
            if self.head_params:
                torch.nn.utils.clip_grad_norm_(self.head_params, 1.0)
        self.scaler.step(self.opt)
        self.scaler.update()
        return pred, loss, logs

    def _install_signal_handler(self):
        import signal
        import threading
        if threading.current_thread() is not threading.main_thread():
            return
        def handler(signum, frame):
            self.stop_requested = True
            print(f"\n  signal {signum}: saving a checkpoint before stopping...")
        try:
            signal.signal(signal.SIGTERM, handler)
        except (ValueError, OSError):
            pass

    def train(self) -> bool:
        """Returns True when training reached total_iters, False when it paused (budget/interrupt)."""
        c = self.cfg
        if self.it >= self.total_iters:
            print(f"\nCheckpoint is already at iteration {self.it} >= total_iters={self.total_iters}: nothing to train.\n"
                  f"Raise --total_iters to continue training.")
            return True
        if not self.data.train:
            print("\nNo training data found; skipping training.")
            return True
        if self.is_main:
            print(f"\n=== Training {c.run_name}: iters {self.it}->{self.total_iters}, AMP={self.use_amp} ({self.amp_dtype}), "
                  f"{self.mode}, batch={c.batch_mode}, budget={c.time_budget_hours:g} h ({c.budget_mode}), "
                  f"saves: latest every {c.ckpt_every} it / {c.save_every_minutes:g} min, ckpt every {c.save_every} it ===")
        if self.dev.type == "cuda":
            torch.backends.cudnn.benchmark = True
        self._install_signal_handler()
        try:
            self._loop()
        except KeyboardInterrupt:
            self.paused = True
            print("\n  interrupted: saving checkpoint...")
            self.checkpoint("interrupt")
            raise
        if self.paused:
            self.checkpoint("interrupt")
            if self.is_main:
                print(f"  training paused at iter {self.it}/{self.total_iters}. Save this notebook version, attach its "
                      f"output to the next session and run the same command: it resumes automatically.")
            return False
        self.checkpoint("final")
        self.export_final()
        if self.is_main and not os.path.exists(os.path.join(self.run_dir, "best_ema.pth")):
            self._save("best_ema.pth", ema_only=True)
        return True

    def _loop(self):
        c = self.cfg
        self.model.train()
        bad_steps, t_last, n_since, t_data = 0, time.time(), 0, 0.0
        while self.it < self.total_iters:
            si, patch, cfg_batch, end = self.stage_at(self.it)
            batch = self.global_batch(patch, cfg_batch)
            self.model.train()
            loader, k = self._loader(patch, batch, end - self.it, c.seed + self.it)
            pbar = tqdm(total=end - self.it, desc=f"stage{si} p{patch} b{batch}" + (f" ({k} crops/frame)" if k > 1 else ""),
                        leave=False, disable=not self.is_main)
            t_fetch, t_stage, n_stage, refit = time.time(), None, 0, False
            for deg, clean in loader:
                if deg.dim() == 5:  # multi-crop: (B, k, C, p, p) -> (B*k, C, p, p)
                    deg, clean = deg.flatten(0, 1), clean.flatten(0, 1)
                t_data += time.time() - t_fetch
                deg, clean = deg.to(self.dev, non_blocking=True), clean.to(self.dev, non_blocking=True)
                lr = self.lr_at(self.it)
                try:
                    res = self._step(deg, clean, lr)
                except RuntimeError as e:
                    if not _is_oom(e) or self.dist or c.grad_checkpoint:
                        raise
                    self.opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    set_block_checkpointing(self.model, True)
                    self.cfg = c = dataclasses.replace(c, grad_checkpoint=True)
                    print(f"  OOM at patch {patch} batch {batch}: enabled gradient checkpointing and retrying.")
                    t_fetch = time.time()
                    continue
                if res is None:
                    bad_steps += 1
                    if bad_steps > 20:
                        raise RuntimeError("20 consecutive non-finite losses: aborting (inspect lr / data).")
                    t_fetch = time.time()
                    continue
                pred, loss, logs = res
                bad_steps = 0
                if self.is_main:
                    self.ema.update(self.model)
                self.it += 1
                n_since += 1
                n_stage += 1
                if hasattr(pbar, "update"):
                    pbar.update(1)
                # measure speed after 10 warm-up steps of the stage, then fit the schedule to the budget once
                if n_stage == 10:
                    t_stage = time.time()
                elif t_stage is not None and n_stage == 40:
                    refit = self._fit_budget(30 / max(time.time() - t_stage, 1e-6))
                if self.is_main and (self.it % c.log_every == 0 or self.it == 1):
                    with torch.no_grad():
                        bpsnr = float(psnr_t(pred.detach().float().clamp(0, 1), clean).mean())
                    dt = time.time() - t_last
                    rec = dict(iter=self.it, lr=lr, loss=float(loss.detach()), psnr_batch=bpsnr,
                               it_per_s=n_since / max(dt, 1e-6), data_frac=t_data / max(dt, 1e-6),
                               patch=patch, batch=batch, **logs)
                    self.history["train"].append(rec)
                    t_last, n_since, t_data = time.time(), 0, 0.0
                    if hasattr(pbar, "set_postfix"):
                        pbar.set_postfix(loss=f"{rec['loss']:.4f}", psnr=f"{bpsnr:.2f}", lr=f"{lr:.1e}",
                                         data=f"{100 * rec['data_frac']:.0f}%")
                if self.is_main and (self.it % c.val_every == 0 or self.it == self.total_iters):
                    v = self.validate()
                    self.model.train()
                    self.history["val"].append(dict(iter=self.it, psnr=v))
                    print(f"  [iter {self.it}/{self.total_iters}] val PSNR (EMA, held-out train images) = {v:.3f} dB")
                    if v > self.best:
                        self.best = v
                        self._save("best_ema.pth", ema_only=True, val=v)
                    save_json(self.history, os.path.join(self.run_dir, "history.json"))
                if c.save_every > 0 and self.it % c.save_every == 0:
                    self.checkpoint("step")
                elif self.it % c.ckpt_every == 0:
                    self.checkpoint("interval")
                elif c.save_every_minutes > 0 and time.time() - self.last_save_t > c.save_every_minutes * 60:
                    self.checkpoint("time")
                stop = self.stop_requested or self._over_budget()
                if self.dist:
                    flag = torch.tensor([float(stop)], device=self.dev)
                    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
                    stop = flag.item() > 0
                if stop:
                    self.paused = True
                    break
                t_fetch = time.time()
                if self.it >= end or refit:   # stage finished, or the schedule was rescaled
                    break
            if hasattr(pbar, "close"):
                pbar.close()
            del loader
            if self.paused:
                return


# ==============================================================================
# 11. EVALUATION + FIDELITY (uncertainty calibration, conformal coverage, sparsification)
# ==============================================================================
def radial_power(err: torch.Tensor, nbins: int = 48) -> np.ndarray:
    """Radially averaged power spectrum of an error image, normalised frequency in [0,1]: which
    frequency bands the restoration fails to recover."""
    e = err.float().mean(1)[0]
    H, W = e.shape
    P = torch.fft.rfft2(e - e.mean(), norm="ortho").abs() ** 2
    fy = torch.fft.fftfreq(H, device=e.device).abs().view(H, 1)
    fx = torch.fft.rfftfreq(W, device=e.device).view(1, -1)
    r = (torch.sqrt(fx ** 2 + fy ** 2) / math.sqrt(0.5)).clamp(max=0.9999)
    idx = (r * nbins).long().flatten()
    s = torch.bincount(idx, weights=P.flatten(), minlength=nbins)
    n = torch.bincount(idx, minlength=nbins).clamp_min(1)
    return (s / n).cpu().numpy()


def sparsification(b: np.ndarray, err: np.ndarray, n_points: int = 40) -> Dict[str, Any]:
    """Sparsification curves (Ilg et al., 2018): remove the most-uncertain pixels first. AUSE is
    the area between the model's curve and the oracle's (which removes the largest errors first)."""
    fr = np.linspace(0.0, 0.95, n_points)
    def curve(order):
        e2 = err[order] ** 2
        csum = np.cumsum(e2[::-1])[::-1]
        n = len(e2)
        out = []
        for f in fr:
            k = int(f * n)
            out.append(math.sqrt(csum[k] / (n - k)) if k < n else 0.0)
        out = np.asarray(out)
        return out / max(out[0], 1e-12)
    model_c, oracle_c = curve(np.argsort(-b)), curve(np.argsort(-err))
    return dict(fractions=fr.tolist(), model=model_c.tolist(), oracle=oracle_c.tolist(),
                ause=float(np.trapezoid(model_c - oracle_c, fr) if hasattr(np, "trapezoid") else np.trapz(model_c - oracle_c, fr)))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


@torch.no_grad()
def calibrate_conformal(model: nn.Module, val: Optional[Dataset], cfg: Config) -> Optional[float]:
    """Split-conformal quantile q of normalised residuals |y - y_hat| / b on held-out TRAIN images;
    the interval y_hat +/- q*b then targets (1 - alpha) pixel coverage. Pixels are not exchangeable,
    so coverage is reported empirically on the test sets rather than claimed."""
    if val is None or len(val) == 0 or getattr(model, "scale_head", None) is None:
        return None
    dev = torch.device(cfg.device)
    rng = np.random.default_rng(cfg.seed)
    scores = []
    for deg, clean, _ in DataLoader(val, batch_size=1):
        out, aux = restore(model, deg.to(dev), cfg)
        if "log_b" not in aux:
            return None
        s = ((out - clean.to(dev)).abs().mean(1) / aux["log_b"].exp()[:, 0]).flatten().cpu().numpy()
        scores.append(rng.choice(s, min(len(s), cfg.calib_pixels_per_image), replace=False))
    s = np.concatenate(scores)
    n = len(s)
    level = min(1.0, math.ceil((n + 1) * (1 - cfg.conformal_alpha)) / n)
    return float(np.quantile(s, level))


class Evaluator:
    def __init__(self, cfg: Config, model: nn.Module, out_dir: str, q_conformal: Optional[float] = None):
        self.cfg, self.model, self.out_dir, self.q = cfg, model, ensure_dir(out_dir), q_conformal
        self.dev = torch.device(cfg.device)

    @torch.no_grad()
    def run(self, name: str, ds: Dataset, tta: bool = False, max_images: int = 0) -> Dict[str, Any]:
        cfg, prot = self.cfg, protocol_for(name)
        self.model.eval()
        torch.backends.cudnn.benchmark = False  # varying test sizes: re-tuning per size costs time
        img_dir = ensure_dir(os.path.join(self.out_dir, name + ("_tta" if tta else "")))
        per, spec_in, spec_out, bs, es = [], 0.0, 0.0, [], []
        cov_hits, cov_n, widths = 0.0, 0, []
        rng = np.random.default_rng(cfg.seed)
        loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=min(cfg.num_workers, 4))
        n_total = len(ds) if not max_images else min(max_images, len(ds))
        for i, (deg, clean, nm) in enumerate(tqdm(loader, total=n_total, desc=f"eval {name}{'+' if tta else ''}", leave=False)):
            if max_images and i >= max_images:
                break
            deg, clean = deg.to(self.dev), clean.to(self.dev)
            if self.dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            out, aux = restore_tta(self.model, deg, cfg) if tta else restore(self.model, deg, cfg)
            if self.dev.type == "cuda":
                torch.cuda.synchronize()
            ms = (time.time() - t0) * 1000
            outq = quantize8(out) if prot["quantize"] else out.clamp(0, 1)
            base = deg[:, :3] if deg.shape[1] == 3 else 0.5 * (deg[:, :3] + deg[:, 3:6])
            baseq = quantize8(base) if prot["quantize"] else base
            rec = dict(name=nm[0], psnr=float(psnr_t(outq, clean, prot["y"])), ssim=float(ssim_t(outq, clean, prot["y"])),
                       psnr_in=float(psnr_t(baseq, clean, prot["y"])), mae=float((outq - clean).abs().mean()), ms=ms,
                       h=int(deg.shape[-2]), w=int(deg.shape[-1]))
            spec_in = spec_in + radial_power(baseq - clean)
            spec_out = spec_out + radial_power(outq - clean)
            if "log_b" in aux:
                b = aux["log_b"].exp()[:, 0]
                r = (out - clean).abs().mean(1)
                if self.q is not None:
                    cov_hits += float((r <= self.q * b).float().sum())
                    cov_n += r.numel()
                    widths.append(float((2 * self.q * b).mean()))
                bf, rf = b.flatten().cpu().numpy(), r.flatten().cpu().numpy()
                sel = rng.choice(len(bf), min(len(bf), 4000), replace=False)
                bs.append(bf[sel]); es.append(rf[sel])
                rec["spearman_b_err"] = spearman(bf[sel], rf[sel])
            per.append(rec)
            if i < cfg.save_images:
                save_image(base[0], os.path.join(img_dir, f"{i:03d}_{nm[0]}_input.png"))
                save_image(outq[0], os.path.join(img_dir, f"{i:03d}_{nm[0]}_silvanet.png"))
                save_image(clean[0], os.path.join(img_dir, f"{i:03d}_{nm[0]}_gt.png"))
        if not per:
            return {}
        res: Dict[str, Any] = dict(
            dataset=name, tta=tta, n=len(per), protocol=prot,
            psnr=float(np.mean([p["psnr"] for p in per])), ssim=float(np.mean([p["ssim"] for p in per])),
            psnr_in=float(np.mean([p["psnr_in"] for p in per])), mae=float(np.mean([p["mae"] for p in per])),
            ms=float(np.median([p["ms"] for p in per])), per_image=per,
            spectrum_in=(np.asarray(spec_in) / len(per)).tolist(), spectrum_out=(np.asarray(spec_out) / len(per)).tolist())
        if bs:
            B_, E_ = np.concatenate(bs), np.concatenate(es)
            res["sparsification"] = sparsification(B_, E_)
            res["ause"] = res["sparsification"]["ause"]
            res["spearman_b_err"] = spearman(B_, E_)
        if cov_n:
            res["coverage"] = cov_hits / cov_n
            res["target_coverage"] = 1 - cfg.conformal_alpha
            res["interval_width"] = float(np.mean(widths))
        print(f"  {name}{'+' if tta else ''}: PSNR {res['psnr']:.2f} dB  SSIM {res['ssim']:.4f}  "
              f"(input {res['psnr_in']:.2f} dB, {'Y' if prot['y'] else 'RGB'}; n={len(per)}; {res['ms']:.0f} ms/img)")
        return res


@torch.no_grad()
def footprint_consistency(model: nn.Module, ds: Dataset, cfg: Config, n_images: int = 10,
                          footprints: Optional[Sequence[int]] = None, name: str = "") -> Dict[str, float]:
    """PSNR as a function of the inference footprint (tile size; 0 = full image). A train/test-consistent
    model gives a flat curve. Global statistics (MDTA, GroupNorm(1,C)) make it drift; that drift is
    the gap TLC patches at test time."""
    footprints = footprints or cfg.consistency_footprints
    prot = protocol_for(name)
    dev = torch.device(cfg.device)
    out: Dict[str, float] = {}
    imgs = [ds[i] for i in range(min(n_images, len(ds)))]
    for fp in footprints:
        vals = []
        for deg, clean, _ in imgs:
            o, _ = restore(model, deg[None].to(dev), cfg, tile=fp, overlap=max(16, fp // 4) if fp else 0)
            q = quantize8(o) if prot["quantize"] else o.clamp(0, 1)
            vals.append(float(psnr_t(q, clean[None].to(dev), prot["y"])))
        out["full" if fp == 0 else str(fp)] = float(np.mean(vals))
    return out


# ==============================================================================
# 12. COMPLEXITY (honest MACs incl. FFT / grid-sample / einsum; latency; memory)
# ==============================================================================
def count_params(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


@torch.no_grad()
def count_macs(model: nn.Module, h: int, w: int, in_ch: int, device: str) -> Tuple[float, str]:
    """GMACs = FlopCounterMode (convs, matmuls, einsums) / 2 + analytic MACs for ops it cannot see
    (FFT, grid_sample, elementwise attention products), which each module reports in extra_macs.
    v2's thop number silently excluded FFT/unfold/einsum and was measured at 256x256 while the
    baselines in the same table are quoted at 128x128."""
    x = torch.randn(1, in_ch, h, w, device=device)
    was_training = model.training
    model.eval()
    method = "FlopCounterMode+analytic"
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc:
            model(x)
        macs = fc.get_total_flops() / 2.0
    except Exception:
        method = "conv-hooks+analytic"
        macs = 0.0
        hooks = []
        def conv_hook(m, i, o):
            nonlocal macs
            macs += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                hooks.append(m.register_forward_hook(conv_hook))
        model(x)
        for hk in hooks:
            hk.remove()
    extra = sum(getattr(m, "extra_macs", 0) for m in model.modules())
    model.train(was_training)
    return (macs + extra) / 1e9, method


@torch.no_grad()
def measure_latency(model: nn.Module, h: int, w: int, cfg: Config, amp: bool, iters: int = 20, warmup: int = 5) -> Dict[str, float]:
    dev = torch.device(cfg.device)
    x = torch.randn(1, cfg.in_channels, h, w, device=dev)
    model.eval()
    use_amp, dt = amp_settings(cfg)
    use_amp = use_amp and amp
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
        with torch.autocast(device_type=dev.type, dtype=dt, enabled=use_amp):
            for _ in range(warmup):
                model(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(iters):
                model(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
    except RuntimeError as e:
        if _is_oom(e):
            torch.cuda.empty_cache()
            return dict(ms=float("nan"), peak_mem_gb=float("nan"))
        raise
    ms = (time.time() - t0) * 1000 / iters
    mem = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else float("nan")
    return dict(ms=ms, peak_mem_gb=mem)


def benchmark(model: nn.Module, cfg: Config, quick: bool = False) -> Dict[str, Any]:
    res: Dict[str, Any] = {"params_M": count_params(model)}
    for s in (128, 256):
        res[f"gmacs_{s}"], res["mac_method"] = count_macs(model, s, s, cfg.in_channels, cfg.device)
    if not quick:
        is_cuda = cfg.device.startswith("cuda")
        it = 20 if is_cuda else 2
        res["latency_256_fp32"] = measure_latency(model, 256, 256, cfg, amp=False, iters=it, warmup=2)
        if is_cuda:
            res["latency_256_amp"] = measure_latency(model, 256, 256, cfg, amp=True, iters=it)
            res["latency_720p_amp"] = measure_latency(model, 720, 1280, cfg, amp=True, iters=5, warmup=2)
    print(f"\n=== Complexity === params {res['params_M']:.2f} M | GMACs@128 {res['gmacs_128']:.2f} | "
          f"GMACs@256 {res['gmacs_256']:.2f} ({res['mac_method']})")
    for k in ("latency_256_fp32", "latency_256_amp", "latency_720p_amp"):
        if k in res:
            print(f"  {k}: {res[k]['ms']:.1f} ms, peak {res[k]['peak_mem_gb']:.2f} GB")
    return res


# ==============================================================================
# 13. EXPLAINABILITY: mechanism maps, effective receptive field, LAM attribution, deletion fidelity
# ==============================================================================
def _hsv_orientation(theta: np.ndarray, coh: np.ndarray) -> np.ndarray:
    """Orientation map: hue = orientation (mod pi), saturation = 1, value = coherence."""
    from matplotlib.colors import hsv_to_rgb
    hue = (theta % math.pi) / math.pi
    hsv = np.stack([hue, np.ones_like(hue), np.clip(coh / max(coh.max(), 1e-6), 0, 1)], -1)
    return hsv_to_rgb(hsv)


def _imshow(ax, img, title, cmap=None, vmin=None, vmax=None, cbar=False):
    im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
    if cbar:
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    return im


def _np_img(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().clamp(0, 1).cpu()[:3].permute(1, 2, 0).numpy()


def edge_energy(img: torch.Tensor, box: Tuple[int, int, int, int]) -> torch.Tensor:
    """LAM target (Gu & Dong, CVPR'21): gradient magnitude inside a box of the restored image."""
    y0, x0, y1, x1 = box
    g = img.float().mean(1, keepdim=True)
    gx = g[..., :, 1:] - g[..., :, :-1]
    gy = g[..., 1:, :] - g[..., :-1, :]
    return gx[..., y0:y1, x0:x1 - 1].abs().sum() + gy[..., y0:y1 - 1, x0:x1].abs().sum()


def gini(a: np.ndarray) -> float:
    a = np.sort(np.abs(a.flatten())) + 1e-12
    n = len(a)
    return float((2 * np.sum(np.arange(1, n + 1) * a)) / (n * a.sum()) - (n + 1) / n)


class Explainer:
    def __init__(self, cfg: Config, model: nn.Module, out_dir: str):
        self.cfg, self.model, self.out_dir = cfg, model, ensure_dir(out_dir)
        self.dev = torch.device(cfg.device)

    @torch.no_grad()
    def capture(self, x: torch.Tensor):
        self.model.eval()
        self.model.set_capture(True)
        out, aux = self.model(x, return_aux=True)
        maps = {n: m.last for n, m in self.model.named_modules() if isinstance(m, Capturable) and hasattr(m, "last")}
        self.model.set_capture(False)
        return out.float(), aux, maps

    # ------------------------------------------------------------------ mechanism figures
    def mechanism_figures(self, x: torch.Tensor, clean: torch.Tensor, tag: str) -> Dict[str, Any]:
        out, aux, maps = self.capture(x)
        H, W = x.shape[-2:]
        stats: Dict[str, Any] = {}
        base = x[:, :3] if x.shape[1] == 3 else 0.5 * (x[:, :3] + x[:, 3:6])
        err = (out.clamp(0, 1) - clean).abs().mean(1)[0].cpu().numpy()

        # (a) restoration + error + uncertainty
        ncol = 5 if "log_b" in aux else 4
        fig, ax = plt.subplots(1, ncol, figsize=(3.2 * ncol, 3.4))
        _imshow(ax[0], _np_img(base[0]), f"input ({float(psnr_t(base, clean)):.2f} dB)")
        _imshow(ax[1], _np_img(out[0]), f"SILVANet ({float(psnr_t(out.clamp(0, 1), clean)):.2f} dB)")
        _imshow(ax[2], _np_img(clean[0]), "ground truth")
        _imshow(ax[3], err, "|error|", "inferno", 0, max(0.1, float(np.percentile(err, 99.5))), True)
        if "log_b" in aux:
            b = aux["log_b"].exp()[0, 0].cpu().numpy()
            _imshow(ax[4], b, f"predicted scale b (rho={spearman(b.flatten(), err.flatten()):.2f})", "inferno", cbar=True)
        fig.tight_layout(); fig.savefig(os.path.join(self.out_dir, f"{tag}_restoration.png"), dpi=140); plt.close(fig)

        # (b) OSLA orientation fields with sampling glyphs + reach / entropy
        osla = [(n, m) for n, m in maps.items() if "theta" in m]
        if osla:
            pick = [osla[0]] + ([osla[len(osla) // 2]] if len(osla) > 2 else []) + ([osla[-1]] if len(osla) > 1 else [])
            fig, ax = plt.subplots(len(pick), 4, figsize=(13, 3.3 * len(pick)), squeeze=False)
            for r, (n, m) in enumerate(pick):
                th, co = m["theta"][0, 0].numpy(), m["coherence"][0, 0].numpy()
                fh, fw = th.shape
                scale = H / fh
                _imshow(ax[r, 0], _np_img(base[0]), f"{n}\nsteered line samples (red: top-weighted head, cyan: 2nd)")
                step = max(1, fh // 8)
                wts = m["weights"][0].numpy()                      # (h, fh, fw) steering weights
                offs = m["offsets"]
                for yy in range(step // 2, fh, step):
                    for xx in range(step // 2, fw, step):
                        order = np.argsort(-wts[:, yy, xx])
                        for hh, col in ((order[0], "r"), (order[min(1, len(order) - 1)], "c")):
                            pts = np.array(offs[hh], dtype=np.float32)
                            px = (xx + pts[:, 1] + 0.5) * scale
                            py = (yy + pts[:, 0] + 0.5) * scale
                            ax[r, 0].plot(px, py, "-", color=col, lw=0.8 * float(wts[hh, yy, xx]) + 0.2, alpha=0.9)
                            ax[r, 0].plot(px, py, ".", color=col, ms=1.5)
                ax[r, 0].set_xlim(0, W); ax[r, 0].set_ylim(H, 0)
                _imshow(ax[r, 1], _hsv_orientation(th, co), "orientation (hue) x coherence (value)")
                _imshow(ax[r, 2], m["reach"][0].mean(0).numpy() * scale, "mean attended distance (input px)", "viridis", cbar=True)
                _imshow(ax[r, 3], m["entropy"][0].mean(0).numpy(), "attention entropy (norm.)", "magma", 0, 1, True)
                stats[f"osla_reach_px/{n}"] = float(m["reach"].mean() * scale)
                stats[f"osla_entropy/{n}"] = float(m["entropy"].mean())
                stats[f"osla_coherence/{n}"] = float(co.mean())
            fig.tight_layout(); fig.savefig(os.path.join(self.out_dir, f"{tag}_orientation_steering.png"), dpi=130); plt.close(fig)

        # (c) SW-FFN spectral Wiener gains: 2D spectrum, radial profile, band maps
        sw = [(n, m) for n, m in maps.items() if "spectrum" in m]
        if sw:
            fig = plt.figure(figsize=(15, 7.5))
            gsp = fig.add_gridspec(2, 4)
            axp = fig.add_subplot(gsp[0, 0])
            cmap = plt.get_cmap("viridis")
            for j, (n, m) in enumerate(sw):
                spec, rad = m["spectrum"].numpy(), m["radius"].numpy()
                order = np.argsort(rad.flatten())
                rr, gg = rad.flatten()[order], spec.flatten()[order]
                ub = np.unique(np.round(rr, 3))
                prof = [gg[np.isclose(np.round(rr, 3), u)].mean() for u in ub]
                axp.plot(ub, prof, color=cmap(j / max(1, len(sw) - 1)), lw=1, alpha=0.85)
                stats[f"swffn_gain_low/{n}"] = float(m["bands"][:, 0].mean())
                stats[f"swffn_gain_high/{n}"] = float(m["bands"][:, 2].mean())
            axp.axhline(1.0, color="k", ls="--", lw=0.6)
            axp.set_xlabel("normalised radial frequency"); axp.set_ylabel("mean gain G")
            axp.set_title("SW-FFN radial gain per block\n(dark=encoder, bright=decoder)", fontsize=8)
            first, last = sw[0], sw[-1]
            for k, (n, m) in enumerate((first, last)):
                a = fig.add_subplot(gsp[0, 1 + k])
                spec = m["spectrum"].numpy()
                _imshow(a, np.fft.fftshift(spec, axes=0), f"2D gain (rows: fy centred, cols: fx>=0)\n{n}", "coolwarm", cbar=True)
            names = ("low band", "mid band", "high band")
            for k in range(3):
                a = fig.add_subplot(gsp[1, k])
                _imshow(a, last[1]["bands"][0, k].numpy(), f"{names[k]} gain map ({last[0]})", "coolwarm", cbar=True)
            a = fig.add_subplot(gsp[1, 3])
            _imshow(a, _np_img(base[0]), "input")
            fig.tight_layout(); fig.savefig(os.path.join(self.out_dir, f"{tag}_spectral_wiener.png"), dpi=130); plt.close(fig)

        # (d) LQC skip gates, (e) FLTA channel-attention entropy
        lqc = [(n, m) for n, m in maps.items() if "gate" in m]
        fl = [(n, m) for n, m in maps.items() if "entropy" in m and "theta" not in m]
        cols = max(len(lqc), 1) + max(min(len(fl), 4), 1)
        fig, ax = plt.subplots(2, cols, figsize=(3.3 * cols, 6.4), squeeze=False)
        for j, (n, m) in enumerate(lqc):
            _imshow(ax[0, j], m["gate"][0, 0].numpy(), f"skip gate {n}", "plasma", 0, 1, True)
            if "coherence" in m:
                _imshow(ax[1, j], m["coherence"][0, 0].numpy(), "quadrature coherence", "plasma", 0, 1, True)
            stats[f"skip_gate_mean/{n}"] = float(m["gate"].mean())
        for j, (n, m) in enumerate(fl[:4]):
            c = max(len(lqc), 1) + j
            _imshow(ax[0, c], m["entropy"][0].numpy(), f"FLTA channel-attn entropy\n{n}", "magma", 0, 1, True)
            stats[f"flta_entropy/{n}"] = float(m["entropy"].mean())
        for a in ax.flat:
            if not a.images:
                a.axis("off")
        fig.tight_layout(); fig.savefig(os.path.join(self.out_dir, f"{tag}_gates_and_channel_attention.png"), dpi=130); plt.close(fig)
        return stats

    # ------------------------------------------------------------------ effective receptive field
    def effective_receptive_field(self, crops: List[torch.Tensor], tag: str = "erf") -> Dict[str, float]:
        """Luo et al. (NeurIPS'16): mean |d out(center) / d input|, averaged over real images."""
        self.model.eval()
        acc = None
        for x in crops:
            x = x.clone().to(self.dev).requires_grad_(True)
            out = self.model(x)
            cy, cx = out.shape[-2] // 2, out.shape[-1] // 2
            g, = torch.autograd.grad(out[:, :, cy, cx].sum(), x)
            m = g.abs().sum(1)[0].detach().cpu().numpy()
            acc = m if acc is None else acc + m
        acc = acc / len(crops)
        acc = acc / acc.max()
        yy, xx = np.indices(acc.shape)
        cy, cx = acc.shape[0] // 2, acc.shape[1] // 2
        r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        order = np.argsort(r.flatten())
        cum = np.cumsum(acc.flatten()[order]) / acc.sum()
        r90 = float(r.flatten()[order][np.searchsorted(cum, 0.9)])
        fig, ax = plt.subplots(1, 2, figsize=(8, 3.6))
        _imshow(ax[0], np.log10(acc + 1e-6), "ERF  log10 |grad| (normalised)", "inferno", -4, 0, True)
        ax[1].plot(r.flatten()[order], cum)
        ax[1].axhline(0.9, ls="--", color="k", lw=0.6)
        ax[1].set_xlabel("radius (px)"); ax[1].set_ylabel("cumulative gradient mass")
        ax[1].set_title(f"90% of ERF mass within r = {r90:.1f} px", fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(self.out_dir, f"{tag}.png"), dpi=130); plt.close(fig)
        np.save(os.path.join(self.out_dir, f"{tag}.npy"), acc)
        return {"erf_r90_px": r90}

    # ------------------------------------------------------------------ LAM + deletion fidelity
    def lam(self, x: torch.Tensor, box: Tuple[int, int, int, int], steps: int, sigma: float):
        self.model.eval()
        alphas = torch.linspace(0, 1, steps + 1).tolist()
        path = [gaussian_blur(x, (1 - a) * sigma) for a in alphas]
        attr = torch.zeros_like(x)
        for k in range(1, steps + 1):
            xi = path[k].clone().requires_grad_(True)
            g, = torch.autograd.grad(edge_energy(self.model(xi), box), xi)
            attr += g.detach() * (path[k] - path[k - 1])
        return attr.abs().sum(1)[0].cpu().numpy(), path[0]

    @torch.no_grad()
    def deletion_fidelity(self, x: torch.Tensor, baseline: torch.Tensor, attr: np.ndarray,
                          box: Tuple[int, int, int, int], fracs=(0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5)) -> Dict[str, Any]:
        """Explanation faithfulness: replacing the most-attributed input pixels with the blurred
        baseline should move the LAM target much faster than replacing random pixels."""
        T = lambda inp: float(edge_energy(self.model(inp), box))
        t0, tb = T(x), T(baseline)
        H, W = attr.shape
        order_attr = np.argsort(-attr.flatten())

        def curve(order):
            vals = []
            for f in fracs:
                k = int(f * H * W)
                m = torch.zeros(H * W, device=x.device)
                m[torch.as_tensor(order[:k], device=x.device, dtype=torch.long)] = 1
                m = m.view(1, 1, H, W)
                vals.append(abs(T(x * (1 - m) + baseline * m) - t0) / (abs(tb - t0) + 1e-8))
            return vals

        rng = np.random.default_rng(self.cfg.seed)
        c_attr = curve(order_attr)
        c_rand = np.mean([curve(rng.permutation(H * W)) for _ in range(2)], 0).tolist()
        auc = lambda c: float(np.trapezoid(c, fracs) if hasattr(np, "trapezoid") else np.trapz(c, fracs))
        return dict(fractions=list(fracs), attribution=c_attr, random=c_rand, auc_attr=auc(c_attr), auc_random=auc(c_rand))

    def attribution_figure(self, x: torch.Tensor, tag: str) -> Dict[str, Any]:
        H, W = x.shape[-2:]
        s = max(8, min(H, W) // 8)
        box = (H // 2 - s, W // 2 - s, H // 2 + s, W // 2 + s)
        attr, baseline = self.lam(x, box, self.cfg.lam_steps, self.cfg.lam_sigma)
        di = (1 - gini(attr)) * 100
        fid = self.deletion_fidelity(x, baseline, attr, box)
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
        base = x[:, :3] if x.shape[1] == 3 else 0.5 * (x[:, :3] + x[:, 3:6])
        _imshow(ax[0], _np_img(base[0]), "input + target box")
        ax[0].add_patch(plt.Rectangle((box[1], box[0]), box[3] - box[1], box[2] - box[0], fill=False, ec="lime", lw=1.2))
        a = attr / (attr.max() + 1e-12)
        _imshow(ax[1], np.power(a, 0.5), f"LAM attribution (sqrt)  DI = {di:.1f}", "hot", cbar=True)
        ax[2].plot(fid["fractions"], fid["attribution"], "o-", label=f"attribution order (AUC {fid['auc_attr']:.3f})")
        ax[2].plot(fid["fractions"], fid["random"], "s--", label=f"random order (AUC {fid['auc_random']:.3f})")
        ax[2].set_xlabel("fraction of input pixels deleted"); ax[2].set_ylabel("normalised target change")
        ax[2].set_title("deletion test (explanation fidelity)", fontsize=9); ax[2].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(self.out_dir, f"{tag}_lam_fidelity.png"), dpi=130); plt.close(fig)
        return {"diffusion_index": di, **{k: fid[k] for k in ("auc_attr", "auc_random")}, "deletion": fid}


def run_explainability(cfg: Config, model: nn.Module, data: TaskData) -> Dict[str, Any]:
    out_dir = ensure_dir(os.path.join(cfg.run_dir, "explain"))
    ex = Explainer(cfg, model, out_dir)
    ds = next(iter(data.tests.values()), None) or data.val
    if ds is None or len(ds) == 0:
        print("No data for explainability.")
        return {}
    dev = torch.device(cfg.device)
    stats: Dict[str, Any] = {}
    crops = []
    c = cfg.explain_crop
    for i in range(min(len(ds), max(cfg.explain_samples, cfg.erf_images))):
        deg, clean, name = ds[int(i * max(1, len(ds) // max(cfg.erf_images, 1)))]
        h, w = deg.shape[-2:]
        y, x0 = max(0, (h - c) // 2), max(0, (w - c) // 2)
        deg_c, clean_c = deg[:, y:y + c, x0:x0 + c][None].to(dev), clean[:, y:y + c, x0:x0 + c][None].to(dev)
        crops.append(deg_c)
        if i < cfg.explain_samples:
            tag = f"sample{i}_{name}"
            stats[tag] = ex.mechanism_figures(deg_c, clean_c, tag)
            stats[tag].update({k: v for k, v in ex.attribution_figure(deg_c, tag).items() if k != "deletion"})
    stats["erf"] = ex.effective_receptive_field(crops[: cfg.erf_images])
    save_json(stats, os.path.join(out_dir, "explain_stats.json"))
    print(f"Explainability figures -> {out_dir}")
    return stats


# ==============================================================================
# 14. LITERATURE + TABLES + FIGURES
# ==============================================================================
# Published numbers (as reported by each paper). The FLOPs column of the v2 table matches
# Restormer's 140.99 GMACs at 256x256 divided by 4, i.e. it was quoted at 128x128. Our GMACs are
# therefore reported at 128x128 too (and at 256x256 for completeness). DiNAT-IR's FLOPs resolution
# is unverified.
LITERATURE: Dict[str, List[Dict[str, Any]]] = {
    "deblur": [
        dict(method="Restormer (CVPR'22)", GoPro=(32.92, 0.961), HIDE=(31.22, 0.942), params=26.13, gmacs_128=35.31),
        dict(method="Restormer-Local / TLC (ECCV'22)", GoPro=(33.57, None), HIDE=(None, None), params=26.13, gmacs_128=None),
        dict(method="DiNAT-IR (2025)", GoPro=(33.80, 0.967), HIDE=(31.57, 0.945), params=25.90, gmacs_128=45.62,
             note="FLOPs resolution unverified"),
    ],
    "derain": [
        dict(method="Restormer (CVPR'22)", Rain100H=31.46, Rain100L=38.99, Test2800=34.18, Test1200=33.19, Test100=32.00),
        dict(method="DiNAT-IR (2025)", Rain100H=31.26, Rain100L=38.93, Test2800=33.91, Test1200=32.31, Test100=31.22),
    ],
    "denoise": [
        dict(method="Restormer (CVPR'22)", SIDD=(40.02, 0.960)),
        dict(method="DiNAT-IR (2025)", SIDD=(39.89, 0.960)),
    ],
    "defocus": [
        dict(method="GRL-B (CVPR'23)", DPDD=(27.04, 0.825)),
        dict(method="DiNAT-IR (2025)", DPDD=(27.05, 0.826)),
    ],
}
# The logged SINA-Net v2 run. Invalid protocol: 128x128 centre crops, RGB PSNR for rain, untrained resume.
V2_LOGGED = dict(method="SINA-Net v2 (logged; invalid protocol)", GoPro=(29.21, 0.879), HIDE=(25.83, 0.803),
                 Rain100H=24.97, Rain100L=31.56, Test2800=30.58, Test1200=29.39, Test100=25.36,
                 params=19.66, gmacs_256_lower_bound=67.06, ms_256=448.61)


def _f(v, nd=2) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "—"
    return f"{v:.{nd}f}"


def md_table(headers: List[str], rows: List[List[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join([":--"] + [":-:"] * (len(headers) - 1)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def tex_table(headers: List[str], rows: List[List[str]], caption: str, label: str) -> str:
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("**", "").replace("—", "--").replace("±", r"$\pm$")
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{esc(caption)}}}", rf"\label{{{label}}}",
             r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{l" + "c" * (len(headers) - 1) + "}", r"\toprule",
             " & ".join(esc(h) for h in headers) + r" \\", r"\midrule"]
    lines += [" & ".join(esc(c) for c in r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines)


def build_tables(R: Dict[str, Any], ablation: Optional[Dict[str, Any]]) -> List[Tuple[str, List[str], List[List[str]], str]]:
    """Returns [(caption, headers, rows, label)]."""
    T = R.get("tests", {})
    TT = R.get("tests_tta", {})
    comp = R.get("complexity", {})
    tables = []
    g = lambda d, k, f="psnr": d.get(k, {}).get(f)

    if "GoPro" in T or "HIDE" in T:
        rows = []
        for L in LITERATURE["deblur"]:
            rows.append([L["method"], _f(L["GoPro"][0]), _f(L["GoPro"][1], 3), _f(L["HIDE"][0]), _f(L["HIDE"][1], 3),
                         _f(L["params"]), _f(L.get("gmacs_128"))])
        v = V2_LOGGED
        rows.append([v["method"], _f(v["GoPro"][0]), _f(v["GoPro"][1], 3), _f(v["HIDE"][0]), _f(v["HIDE"][1], 3),
                     _f(v["params"]), f">{v['gmacs_256_lower_bound'] / 4:.2f}*"])
        rows.append(["**SILVANet (ours)**", _f(g(T, "GoPro")), _f(g(T, "GoPro", "ssim"), 3), _f(g(T, "HIDE")),
                     _f(g(T, "HIDE", "ssim"), 3), _f(comp.get("params_M")), _f(comp.get("gmacs_128"))])
        if TT:
            rows.append(["**SILVANet+ (PW x8 TTA)**", _f(g(TT, "GoPro")), _f(g(TT, "GoPro", "ssim"), 3), _f(g(TT, "HIDE")),
                         _f(g(TT, "HIDE", "ssim"), 3), _f(comp.get("params_M")), _f(8 * comp.get("gmacs_128", float("nan")))])
        tables.append(("Motion deblurring (trained on GoPro only; HIDE is zero-shot). RGB PSNR/SSIM on full images. "
                       "GMACs at 128x128. *v2 thop lower bound (excludes FFT/unfold/einsum), rescaled from 256x256.",
                       ["Method", "GoPro PSNR", "GoPro SSIM", "HIDE PSNR", "HIDE SSIM", "Params (M)", "GMACs@128"], rows, "tab:deblur"))

    rain_sets = [s for s in RAIN_TEST_SETS if s in T]
    if rain_sets:
        order = ["Rain100H", "Rain100L", "Test2800", "Test1200", "Test100"]
        hdr = ["Method"] + [f"{s} PSNR/SSIM" for s in order] + ["Avg PSNR"]
        rows = []
        for L in LITERATURE["derain"]:
            rows.append([L["method"]] + [_f(L.get(s)) for s in order] + [_f(float(np.mean([L[s] for s in order])))])
        rows.append([V2_LOGGED["method"]] + [_f(V2_LOGGED.get(s)) for s in order] + ["—"])
        for label, D in (("**SILVANet (ours)**", T), ("**SILVANet+ (PW x8 TTA)**", TT)):
            if not D:
                continue
            vals = [D.get(s, {}).get("psnr") for s in order]
            rows.append([label] + [f"{_f(D[s]['psnr'])}/{_f(D[s]['ssim'], 3)}" if s in D else "—" for s in order] +
                        [_f(float(np.mean([v for v in vals if v is not None]))) if any(v is not None for v in vals) else "—"])
        tables.append(("Deraining (trained on Rain13K). PSNR/SSIM on the Y channel (MATLAB rgb2ycbcr), "
                       "the protocol of Restormer/DiNAT-IR.", hdr, rows, "tab:derain"))

    if "SIDD" in T:
        rows = [[L["method"], _f(L["SIDD"][0]), _f(L["SIDD"][1], 3)] for L in LITERATURE["denoise"]]
        rows.append(["**SILVANet (ours)**", _f(g(T, "SIDD")), _f(g(T, "SIDD", "ssim"), 3)])
        if TT:
            rows.append(["**SILVANet+ (PW x8 TTA)**", _f(g(TT, "SIDD")), _f(g(TT, "SIDD", "ssim"), 3)])
        tables.append(("Real denoising on SIDD (RGB). See notes if the official validation blocks were unavailable.",
                       ["Method", "PSNR", "SSIM"], rows, "tab:sidd"))

    if "DPDD" in T:
        rows = [[L["method"], _f(L["DPDD"][0]), _f(L["DPDD"][1], 3), "—"] for L in LITERATURE["defocus"]]
        rows.append(["**SILVANet (ours)**", _f(g(T, "DPDD")), _f(g(T, "DPDD", "ssim"), 3), _f(g(T, "DPDD", "mae"), 4)])
        tables.append((f"Defocus deblurring on DPDD ({R.get('config', {}).get('dpdd_mode', 'single')}-view input, "
                       "combined test set, RGB).", ["Method", "PSNR", "SSIM", "MAE"], rows, "tab:dpdd"))

    if comp:
        lat = lambda k: _f(comp.get(k, {}).get("ms"), 1) if isinstance(comp.get(k), dict) else "—"
        mem = lambda k: _f(comp.get(k, {}).get("peak_mem_gb"), 2) if isinstance(comp.get(k), dict) else "—"
        rows = [[V2_LOGGED["method"].split(" (")[0], _f(V2_LOGGED["params"]), "—", f">{V2_LOGGED['gmacs_256_lower_bound']:.2f}*",
                 _f(V2_LOGGED["ms_256"], 1), "—", "—", "—"],
                ["**SILVANet (ours)**", _f(comp.get("params_M")), _f(comp.get("gmacs_128")), _f(comp.get("gmacs_256")),
                 lat("latency_256_fp32"), lat("latency_256_amp"), lat("latency_720p_amp"), mem("latency_720p_amp")]]
        tables.append(("Complexity. MACs count convolutions, matmuls and einsums (FlopCounterMode) plus analytic FFT "
                       "and attention products. *v2 thop lower bound. Latency at batch 1 on the evaluation GPU.",
                       ["Model", "Params (M)", "GMACs@128", "GMACs@256", "ms@256 fp32", "ms@256 AMP", "ms@720p AMP", "Mem@720p (GB)"],
                       rows, "tab:complexity"))

    fid = [(n, r) for n, r in T.items() if "coverage" in r or "ause" in r]
    if fid:
        rows = [[n, _f(r.get("coverage", float("nan")) * 100 if "coverage" in r else None, 1),
                 _f(r.get("target_coverage", float("nan")) * 100 if "target_coverage" in r else None, 0),
                 _f(r.get("interval_width"), 4), _f(r.get("ause"), 4), _f(r.get("spearman_b_err"), 3)] for n, r in fid]
        tables.append(("Fidelity of the predicted per-pixel uncertainty: split-conformal coverage, interval width, "
                       "AUSE (lower is better), Spearman correlation between predicted scale and actual error.",
                       ["Test set", "Coverage %", "Target %", "Mean width", "AUSE", "Spearman(b,|e|)"], rows, "tab:fidelity"))

    cons = R.get("consistency", {})
    if cons:
        fps = sorted({k for v in cons.values() for k in v}, key=lambda k: (k == "full", int(k) if k.isdigit() else 0))
        rows = [[m] + [_f(v.get(k)) for k in fps] + [_f(max(v.values()) - min(v.values()), 3)] for m, v in cons.items()]
        tables.append(("Train/test footprint consistency: PSNR vs inference tile size (full = whole image). "
                       "Spread = max - min; smaller means more consistent.",
                       ["Model"] + [f"tile {k}" for k in fps] + ["spread (dB)"], rows, "tab:consistency"))

    ex = R.get("explain", {})
    samp = {k: v for k, v in ex.items() if k.startswith("sample")}
    if samp:
        rows = [[k, _f(v.get("diffusion_index"), 1), _f(v.get("auc_attr"), 3), _f(v.get("auc_random"), 3)] for k, v in samp.items()]
        if "erf" in ex:
            rows.append(["ERF r90 (px)", _f(ex["erf"].get("erf_r90_px"), 1), "", ""])
        tables.append(("Explainability: LAM diffusion index (input range used) and deletion-test AUC; attribution "
                       "AUC above random AUC means the explanation is faithful.",
                       ["Sample", "DI", "Deletion AUC (attr)", "Deletion AUC (random)"], rows, "tab:explain"))

    if ablation and ablation.get("rows"):
        rows_in = ablation["rows"]
        full = next((r for r in rows_in if r["name"].startswith("full")), rows_in[0])
        metric = ablation.get("test_name", "val")
        rows = []
        for r in rows_in:
            d = (r.get("test_psnr") or float("nan")) - (full.get("test_psnr") or float("nan"))
            rows.append([r["name"], _f(r.get("val_psnr")), _f(r.get("test_psnr")), _f(r.get("test_ssim"), 3),
                         ("+" if d > 0 else "") + _f(d), _f(r.get("params_M")), _f(r.get("gmacs_128")),
                         _f(r.get("consistency_spread"), 3)])
        tables.append((f"Ablations (each trained {ablation.get('iters', '?')} iters, identical recipe; test = {metric}, "
                       f"first {ablation.get('test_images', '?')} images, full resolution).",
                       ["Variant", "Val PSNR", f"{metric} PSNR", "SSIM", "Δ vs full", "Params (M)", "GMACs@128", "Footprint spread"],
                       rows, "tab:ablation"))
    return tables


def _savefig(fig, path: str):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    try:
        fig.savefig(os.path.splitext(path)[0] + ".pdf")
    except Exception:
        pass
    plt.close(fig)


def make_figures(R: Dict[str, Any], history: Dict[str, Any], ablation: Optional[Dict[str, Any]], fig_dir: str):
    ensure_dir(fig_dir)
    T = R.get("tests", {})
    # training curves
    if history and history.get("train"):
        tr, va = history["train"], history.get("val", [])
        fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
        it = [r["iter"] for r in tr]
        ax[0].semilogy(it, [r["loss"] for r in tr], lw=0.8, label="total")
        for k in ("char", "fft", "nll"):
            if k in tr[0]:
                ax[0].semilogy(it, [max(abs(r.get(k, np.nan)), 1e-6) for r in tr], lw=0.6, label=k)
        ax[0].legend(fontsize=7); ax[0].set_title("training losses"); ax[0].set_xlabel("iteration")
        ax[1].plot(it, [r["psnr_batch"] for r in tr], lw=0.6, alpha=0.6, label="train batch")
        if va:
            ax[1].plot([r["iter"] for r in va], [r["psnr"] for r in va], "o-", label="val (EMA)")
        ax[1].legend(fontsize=7); ax[1].set_title("PSNR (dB)")
        ax[2].plot(it, [r["lr"] for r in tr]); ax[2].set_title("learning rate (warmup + cosine, by iteration)")
        ax2 = ax[2].twinx()
        ax2.step(it, [r["patch"] for r in tr], color="tab:red", lw=0.8, where="post"); ax2.set_ylabel("patch", color="tab:red")
        _savefig(fig, os.path.join(fig_dir, "training_curves.png"))
    # per-image analysis
    if T:
        names = list(T)
        n = len(names)
        fig, ax = plt.subplots(2, n, figsize=(3.6 * n, 6.8), squeeze=False)
        for j, k in enumerate(names):
            per = T[k]["per_image"]
            pin, pout = np.array([p["psnr_in"] for p in per]), np.array([p["psnr"] for p in per])
            ax[0, j].hist(pout - pin, bins=40, color="tab:green", alpha=0.8)
            ax[0, j].axvline(0, color="k", lw=0.6)
            ax[0, j].set_title(f"{k}: PSNR gain (mean {np.mean(pout - pin):+.2f} dB)", fontsize=8)
            ax[1, j].scatter(pin, pout, s=4, alpha=0.5)
            lo, hi = min(pin.min(), pout.min()), max(pin.max(), pout.max())
            ax[1, j].plot([lo, hi], [lo, hi], "k--", lw=0.6)
            ax[1, j].set_xlabel("input PSNR"); ax[1, j].set_ylabel("output PSNR")
        _savefig(fig, os.path.join(fig_dir, "per_image_gain.png"))
        # error spectra
        fig, ax = plt.subplots(1, n, figsize=(3.8 * n, 3.4), squeeze=False)
        for j, k in enumerate(names):
            si, so = np.array(T[k]["spectrum_in"]), np.array(T[k]["spectrum_out"])
            f = (np.arange(len(si)) + 0.5) / len(si)
            ax[0, j].semilogy(f, si + 1e-12, label="input error")
            ax[0, j].semilogy(f, so + 1e-12, label="SILVANet error")
            ax[0, j].set_title(f"{k}: radial error spectrum", fontsize=8); ax[0, j].set_xlabel("normalised frequency")
            ax[0, j].legend(fontsize=7)
        _savefig(fig, os.path.join(fig_dir, "error_spectra.png"))
        # sparsification
        sp = [(k, T[k]["sparsification"]) for k in names if "sparsification" in T[k]]
        if sp:
            fig, ax = plt.subplots(1, len(sp), figsize=(3.6 * len(sp), 3.3), squeeze=False)
            for j, (k, s) in enumerate(sp):
                ax[0, j].plot(s["fractions"], s["model"], label="by predicted b")
                ax[0, j].plot(s["fractions"], s["oracle"], "--", label="oracle")
                ax[0, j].set_title(f"{k}: sparsification (AUSE {s['ause']:.3f})", fontsize=8)
                ax[0, j].set_xlabel("fraction removed"); ax[0, j].set_ylabel("rel. RMSE"); ax[0, j].legend(fontsize=7)
            _savefig(fig, os.path.join(fig_dir, "uncertainty_sparsification.png"))
    # Pareto vs literature (deblurring)
    comp = R.get("complexity", {})
    if "GoPro" in T and comp.get("gmacs_128"):
        fig, ax = plt.subplots(figsize=(5.2, 4))
        for L in LITERATURE["deblur"]:
            if L.get("gmacs_128") and L["GoPro"][0]:
                ax.scatter(L["gmacs_128"], L["GoPro"][0], s=L["params"] * 12, alpha=0.5)
                ax.annotate(L["method"], (L["gmacs_128"], L["GoPro"][0]), fontsize=7)
        ax.scatter(comp["gmacs_128"], T["GoPro"]["psnr"], s=comp["params_M"] * 12, color="tab:red", alpha=0.7)
        ax.annotate("SILVANet (ours)", (comp["gmacs_128"], T["GoPro"]["psnr"]), fontsize=8, color="tab:red")
        ax.set_xlabel("GMACs @128x128"); ax.set_ylabel("GoPro PSNR (dB)"); ax.set_title("accuracy vs compute (bubble = params)", fontsize=9)
        _savefig(fig, os.path.join(fig_dir, "pareto_gopro.png"))
    # consistency
    cons = R.get("consistency", {})
    if cons:
        fig, ax = plt.subplots(figsize=(5, 3.6))
        for m, v in cons.items():
            ks = sorted(v, key=lambda k: (k == "full", int(k) if k.isdigit() else 0))
            ax.plot(range(len(ks)), [v[k] for k in ks], "o-", label=m)
            ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks)
        ax.set_xlabel("inference footprint (tile px)"); ax.set_ylabel("PSNR (dB)")
        ax.set_title("train/test consistency (flat = consistent)", fontsize=9); ax.legend(fontsize=6)
        _savefig(fig, os.path.join(fig_dir, "footprint_consistency.png"))
    # ablation bars
    if ablation and ablation.get("rows"):
        rows = ablation["rows"]
        full = next((r for r in rows if r["name"].startswith("full")), rows[0])
        others = [r for r in rows if r is not full and r.get("test_psnr") is not None]
        if others:
            d = [r["test_psnr"] - full["test_psnr"] for r in others]
            fig, ax = plt.subplots(figsize=(7, 0.35 * len(others) + 1.2))
            ax.barh([r["name"] for r in others], d, color=["tab:red" if x < 0 else "tab:green" for x in d])
            ax.axvline(0, color="k", lw=0.6); ax.set_xlabel("Δ PSNR vs full SILVANet (dB)")
            ax.set_title("ablations (negative = component helps)", fontsize=9)
            _savefig(fig, os.path.join(fig_dir, "ablation_deltas.png"))


def write_report(cfg: Config) -> str:
    rd = cfg.run_dir
    R = load_json(os.path.join(rd, "results.json"), {}) or {}
    H = load_json(os.path.join(rd, "history.json"), {}) or {}
    A = load_json(os.path.join(cfg.work_dir, f"{cfg.run_name}_ablations.json"), None)
    abl_cons = (A or {}).get("consistency", {})
    if abl_cons:
        R.setdefault("consistency", {}).update(abl_cons)
    rep = ensure_dir(os.path.join(rd, "report"))
    tables = build_tables(R, A)
    md = [f"# SILVANet report: {cfg.run_name}\n", f"Weights: `{R.get('weights', '?')}`\n"]
    tex = ["% auto-generated by silvanet.py (requires \\usepackage{booktabs,graphicx})\n"]
    for cap, hdr, rows, label in tables:
        md += [f"**{cap}**\n", md_table(hdr, rows), ""]
        tex.append(tex_table(hdr, rows, cap, label))
    for note in R.get("notes", []):
        md.append(f"> NOTE: {note}")
    with open(os.path.join(rep, "tables.md"), "w") as fh:
        fh.write("\n".join(md))
    with open(os.path.join(rep, "tables.tex"), "w") as fh:
        fh.write("\n".join(tex))
    with open(os.path.join(rep, "summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "psnr", "ssim", "psnr_input", "n", "protocol", "tta"])
        for key in ("tests", "tests_tta"):
            for n, r in R.get(key, {}).items():
                w.writerow([n, r.get("psnr"), r.get("ssim"), r.get("psnr_in"), r.get("n"),
                            "Y" if r.get("protocol", {}).get("y") else "RGB", key == "tests_tta"])
    make_figures(R, H, A, os.path.join(rep, "figures"))
    print("\n".join(md[:60]))
    print(f"\nReport (tables.md / tables.tex / summary.csv / figures) -> {rep}")
    return rep


# ==============================================================================
# 15. ABLATIONS
# ==============================================================================
ABLATIONS: Dict[str, Dict[str, Any]] = {
    "full (SILVANet)": {},
    "w/o OSLA (FLTA only)": {"mixer": "flta"},
    "w/o FLTA (OSLA only)": {"mixer": "osla"},
    "OSLA w/o structure-tensor steering": {"osla_steer": False},
    "OSLA w/o head fan": {"osla_fan": False},
    "FLTA -> global MDTA (Restormer)": {"mixer": "alternate_mdta"},
    "FLTA w/o window shift": {"flta_mode": "fixed"},
    "FLTA Hann-overlap windows (4x cost)": {"flta_mode": "overlap"},
    "SW-FFN -> GDFN (Restormer)": {"ffn": "gdfn"},
    "SW-FFN w/o Wiener adaptivity": {"ffn": "swffn_static"},
    "SW-FFN WOLA overlap (4x cost)": {"stft_mode": "overlap"},
    "SW-FFN -> DFFN-style (FFTformer)": {"ffn": "dffn_static"},
    "LQC -> additive skip": {"skip_fusion": "add"},
    "LQC -> concat skip": {"skip_fusion": "concat"},
    "LQC -> v2 Hilbert coherence gate": {"skip_fusion": "legacy"},
    "LayerNorm -> GroupNorm(1,C) (v2)": {"norm": "gn"},
    "w/o FFT loss": {"lambda_fft": 0.0},
    "mixer -> v2 KL-DiNA": {"mixer": "kl_dina"},
    "Restormer-like (MDTA + GDFN + concat)": {"mixer": "mdta", "ffn": "gdfn", "skip_fusion": "concat"},
}


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:48]


def run_ablations(cfg: Config) -> Dict[str, Any]:
    names = list(cfg.ablation_list) or list(ABLATIONS)
    unknown = [n for n in names if n not in ABLATIONS]
    if unknown:
        raise ValueError(f"unknown ablations {unknown}; choose from {list(ABLATIONS)}")
    path = os.path.join(cfg.work_dir, f"{cfg.run_name}_ablations.json")
    store = load_json(path, None) or {"rows": [], "consistency": {}}
    done = {r["name"] for r in store["rows"]}
    data = build_task_data(dataclasses.replace(cfg, max_test_images=cfg.ablation_test_images), need_train=True)
    test_name = next(iter(data.tests), None)
    store.update(iters=cfg.ablation_iters, test_images=cfg.ablation_test_images, test_name=test_name or "val")
    for name in names:
        if name in done:
            print(f"[ablation] {name}: done, skipping")
            continue
        over = dict(ABLATIONS[name])
        acfg = dataclasses.replace(cfg, **over, total_iters=cfg.ablation_iters,
                                   warmup_iters=min(cfg.warmup_iters, max(1, cfg.ablation_iters // 20)),
                                   progressive=((1.0, cfg.ablation_patch, cfg.ablation_batch),),
                                   val_every=max(1, cfg.ablation_iters // 4), ckpt_every=max(1, cfg.ablation_iters // 4),
                                   run_name=f"{cfg.run_name}_abl_{_slug(name)}", tta=False, time_budget_hours=0.0,
                                   batch_mode="fixed", resume_from="")
        main_rank = dist_env()[0] == 0
        if main_rank:
            print(f"\n######## ablation: {name}  {over}")
        set_seed(cfg.seed, cfg.deterministic)
        model = SILVANet(acfg).to(acfg.device)
        comp = benchmark(model, acfg, quick=True) if main_rank else {}
        Trainer(acfg, model, data, acfg.run_dir).train()
        if not main_rank:  # other ranks go straight to the next ablation (DDP init waits for rank 0)
            continue
        load_best(model, acfg.run_dir)
        row = dict(name=name, overrides=over, params_M=comp["params_M"], gmacs_128=comp["gmacs_128"])
        if data.val is not None:
            ev = Evaluator(acfg, model, os.path.join(acfg.run_dir, "eval"))
            row["val_psnr"] = ev.run("val", data.val)["psnr"]
        if test_name:
            r = Evaluator(acfg, model, os.path.join(acfg.run_dir, "eval")).run(test_name, data.tests[test_name])
            row.update(test_psnr=r["psnr"], test_ssim=r["ssim"])
            cons = footprint_consistency(model, data.tests[test_name], acfg, n_images=8, name=test_name)
            row["consistency"] = cons
            row["consistency_spread"] = max(cons.values()) - min(cons.values())
            if name.startswith(("full", "FLTA -> global", "LayerNorm", "Restormer-like")):
                store["consistency"][name] = cons
        store["rows"].append(row)
        save_json(store, path)
    return store


# ==============================================================================
# 16. SYNTHETIC SMOKE TEST (CPU end-to-end: discovery -> train -> eval -> explain -> ablate -> report)
# ==============================================================================
def _synthetic_scene(rng: np.random.Generator, size: int) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    img = (rng.random(3).astype(np.float32) * 0.5 + 0.25) * (0.6 + 0.4 * xx[..., None])
    for _ in range(int(rng.integers(5, 10))):
        c = rng.random(3).astype(np.float32)
        kind = rng.integers(0, 3)
        if kind == 0:
            y0, x0 = rng.integers(0, size, 2)
            h, w = rng.integers(size // 8, size // 2, 2)
            img[y0:y0 + h, x0:x0 + w] = c
        elif kind == 1:
            cy, cx, r = rng.random() * size, rng.random() * size, rng.random() * size / 4 + 3
            img[(yy * size - cy) ** 2 + (xx * size - cx) ** 2 < r ** 2] = c
        else:
            a, f = rng.random() * math.pi, rng.integers(4, 16)
            stripes = 0.5 + 0.5 * np.sin(2 * math.pi * f * (xx * math.cos(a) + yy * math.sin(a)))
            m = (yy > rng.random()) & (xx > rng.random())
            img[m] = (stripes[..., None] * c)[m]
    return np.clip(img, 0, 1)


def _motion_blur(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    k = 9
    ker = np.zeros((k, k), np.float32)
    a, L = rng.random() * math.pi, rng.integers(3, k)
    for t in np.linspace(-L / 2, L / 2, 4 * k):
        ker[int(round(k // 2 + t * math.sin(a))), int(round(k // 2 + t * math.cos(a)))] = 1
    ker /= ker.sum()
    x = torch.from_numpy(img.transpose(2, 0, 1))[None]
    x = F.conv2d(F.pad(x, (k // 2,) * 4, mode="reflect"), torch.from_numpy(ker)[None, None].expand(3, 1, k, k), groups=3)
    out = x[0].numpy().transpose(1, 2, 0) + rng.normal(0, 0.01, img.shape).astype(np.float32)
    return np.clip(out, 0, 1)


def make_synthetic_datasets(root: str, n_seq: int = 3, per_seq: int = 6, n_test: int = 4, size: int = 96, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    def put(path, arr):
        ensure_dir(os.path.dirname(path))
        Image.fromarray((arr * 255 + 0.5).astype(np.uint8)).save(path)
    for s in range(n_seq):                                      # GoPro-like nested sequences (train)
        for i in range(per_seq):
            sh = _synthetic_scene(rng, size)
            put(os.path.join(root, "Gopro", "train", f"GOPR{s:04d}", "sharp", f"{i:06d}.png"), sh)
            put(os.path.join(root, "Gopro", "train", f"GOPR{s:04d}", "blur", f"{i:06d}.png"), _motion_blur(sh, rng))
    for i in range(n_test):                                     # flat test split + HIDE-like
        for split_root in (os.path.join(root, "Gopro", "test"), os.path.join(root, "HIDE")):
            sh = _synthetic_scene(rng, size + 16)
            put(os.path.join(split_root, "sharp", f"{i:06d}.png"), sh)
            put(os.path.join(split_root, "blur", f"{i:06d}.png"), _motion_blur(sh, rng))
    for i in range(n_test):                                     # Rain-like naming (rain-xxx / norain-xxx)
        sh = _synthetic_scene(rng, size)
        put(os.path.join(root, "rain13k", "test", "Rain100L", "target", f"norain-{i:03d}.png"), sh)
        put(os.path.join(root, "rain13k", "test", "Rain100L", "input", f"rain-{i:03d}.png"), np.clip(sh + 0.2 * (rng.random(sh.shape[:2])[..., None] > 0.97), 0, 1))
    return root


def tiny_overrides() -> Dict[str, Any]:
    return dict(dims=(16, 32, 48, 64), heads=(1, 2, 2, 4), enc_blocks=(1, 2, 2), bottleneck_blocks=2, dec_blocks=(2, 2, 1),
                refinement_blocks=1, flta_windows=(16, 8, 8, 4), num_workers=0, amp=False)


def run_smoke(cfg: Config) -> Dict[str, Any]:
    root = make_synthetic_datasets(os.path.join(cfg.work_dir, "smoke_data"))
    scfg = dataclasses.replace(
        cfg, **tiny_overrides(), mode="full", task="deblur", device="cpu", kaggle_input_root=root, download="never",
        time_budget_hours=0.0, batch_mode="fixed", resume_from="", save_every=12,
        path_gopro=os.path.join(root, "missing_on_purpose"), path_hide=os.path.join(root, "HIDE"),
        run_name="smoke", total_iters=24, warmup_iters=4, progressive=((0.5, 32, 2), (0.5, 48, 2)),
        val_every=12, ckpt_every=12, log_every=4, val_images=3, val_crop=48, explain_crop=64, lam_steps=3,
        erf_images=2, explain_samples=1, save_images=1, tta=True, tile_overlap=16, consistency_footprints=(32, 0),
        ablation_iters=4, ablation_patch=32, ablation_batch=2, ablation_test_images=2,
        ablation_list=("full (SILVANet)", "FLTA -> global MDTA (Restormer)", "SW-FFN -> DFFN-style (FFTformer)"))
    shutil.rmtree(scfg.run_dir, ignore_errors=True)
    for f in glob.glob(os.path.join(scfg.work_dir, "smoke_abl_*")):
        shutil.rmtree(f, ignore_errors=True)
    p = os.path.join(scfg.work_dir, "smoke_ablations.json")
    if os.path.exists(p):
        os.remove(p)
    res = run(scfg)
    run_ablations(scfg)
    write_report(scfg)
    print("\nSMOKE TEST PASSED")
    return res


# ==============================================================================
# 17. MAIN
# ==============================================================================
def run_profile(cfg: Config, data: TaskData, model: nn.Module) -> Dict[str, Any]:
    """--mode profile: measures, on THIS GPU, (a) data-loader throughput, (b) the training step
    time at the first progressive stage, (c) forward time per module type. Use it to tell whether
    you are GPU-bound or input-bound before launching a 12 h run."""
    dev = torch.device(cfg.device)
    _, patch, batch = cfg.progressive[0]
    use_amp, dt = amp_settings(cfg)
    out: Dict[str, Any] = {"patch": patch, "batch": batch, "amp_dtype": str(dt)}
    if data.train:
        tr = Trainer(dataclasses.replace(cfg, resume=False), model, data, os.path.join(cfg.run_dir, "_profile"))
        batch = tr.global_batch(patch, batch)
        out["batch"] = batch
        loader, k = tr._loader(patch, batch, 30, cfg.seed)
        out["crops_per_frame"] = k
        it = iter(loader)
        next(it)
        t0 = time.time()
        for _ in range(20):
            next(it)
        out["data_s_per_batch"] = (time.time() - t0) / 20
        per = batch // tr.n_gpu if not tr.dist else batch // tr.world
        x = torch.rand(per * (tr.n_gpu if tr.mode.startswith("DataParallel") else 1), cfg.in_channels, patch, patch, device=dev)
        y = torch.rand(x.shape[0], 3, patch, patch, device=dev)
        for _ in range(3):
            tr._step(x, y, cfg.lr)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(10):
            tr._step(x, y, cfg.lr)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        out["gpu_s_per_step"] = (time.time() - t0) / 10
        out["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else float("nan")
    times: Dict[str, float] = {}
    hooks = []
    def pre(m, i):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        m._t0 = time.time()
    def post(m, i, o):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        times[type(m).__name__] = times.get(type(m).__name__, 0.0) + time.time() - m._t0
    kinds = (OrientationSteeredLineAttention, FootprintLockedTransposedAttention, STFTWienerGate, GatedFFN,
             QuadratureCoherenceFusion, LocalBlock, OrientationField, LayerNorm2d)
    for m in model.modules():
        if isinstance(m, kinds):
            hooks += [m.register_forward_pre_hook(pre), m.register_forward_hook(post)]
    model.eval()
    with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=dt, enabled=use_amp):
        xx = torch.rand(batch, cfg.in_channels, patch, patch, device=dev)
        model(xx)
        times.clear()
        model(xx)
    for h in hooks:
        h.remove()
    out["forward_ms_by_module (inclusive)"] = {k: round(v * 1000, 2) for k, v in sorted(times.items(), key=lambda kv: -kv[1])}
    print("\n=== Profile ===")
    print(json.dumps(out, indent=2))
    if "gpu_s_per_step" in out:
        bound = "INPUT-bound (raise num_workers / pre-tile data)" if out["data_s_per_batch"] > out["gpu_s_per_step"] else "GPU-bound"
        print(f"-> {out['gpu_s_per_step']:.3f} s/step on GPU vs {out['data_s_per_batch']:.3f} s/batch from the loader: {bound}. "
              f"Projected {cfg.total_iters} iters at this stage: {cfg.total_iters * max(out['gpu_s_per_step'], out['data_s_per_batch']) / 3600:.1f} h")
    save_json(out, os.path.join(cfg.run_dir, "profile.json"))
    return out


def run(cfg: Config) -> Dict[str, Any]:
    set_seed(cfg.seed, cfg.deterministic)
    ensure_dir(cfg.run_dir)
    if cfg.mode == "smoke":
        return run_smoke(cfg)
    if cfg.mode == "report":
        write_report(cfg)
        return {}
    data_modes = ("full", "train", "eval", "explain", "ablate", "profile", "download")
    if cfg.mode in data_modes and dist_env()[1] == 1:   # single process: before any DDP worker exists
        prepare_datasets(cfg, need_train=cfg.mode in ("full", "train", "ablate", "profile", "download"))
    if cfg.mode == "download":
        return {}
    if maybe_spawn_ddp(cfg):  # one process per GPU did the whole run; rank 0 wrote everything
        return load_json(os.path.join(cfg.run_dir, "results.json"), {}) or {}
    cfg = setup_distributed(cfg)
    rank, world, _ = dist_env()
    main_rank = rank == 0
    if world > 1 and cfg.mode in data_modes and not os.environ.get("SILVANET_DATA_READY"):
        if main_rank:  # launched by torchrun: rank 0 downloads, the others wait
            prepare_datasets(cfg, need_train=cfg.mode in ("full", "train", "ablate", "profile"))
        torch.distributed.barrier()
    if cfg.mode == "ablate":
        store = run_ablations(cfg)
        teardown_distributed()
        if main_rank:
            write_report(cfg)
        return store
    if main_rank:
        save_json(asdict(cfg), os.path.join(cfg.run_dir, "config.json"))
    need_train = cfg.mode in ("full", "train", "profile")
    data = build_task_data(cfg, need_train=need_train)
    model = SILVANet(cfg).to(cfg.device)
    if cfg.mode == "profile":
        return run_profile(cfg, data, model)
    R: Dict[str, Any] = (load_json(os.path.join(cfg.run_dir, "results.json"), {}) or {}) if main_rank else {}
    R["config"] = asdict(cfg)
    if main_rank:
        R["complexity"] = benchmark(model, cfg, quick=cfg.mode == "train")
    if cfg.mode == "benchmark":
        save_json(R, os.path.join(cfg.run_dir, "results.json"))
        return R
    finished = True
    if need_train:
        finished = Trainer(cfg, model, data, cfg.run_dir).train()
    if not finished:
        teardown_distributed()
        print("Training paused (time budget / interrupt); evaluation skipped until training completes.")
        return R
    if world > 1:  # evaluation/explainability run on rank 0 only; the other GPUs are released
        teardown_distributed()
        if not main_rank:
            return {}
    R["weights"] = load_best(model, cfg.run_dir)
    model.eval()
    if cfg.mode in ("full", "eval"):
        q = calibrate_conformal(model, data.val, cfg)
        R["conformal_q"] = q
        ev = Evaluator(cfg, model, os.path.join(cfg.run_dir, "eval"), q)
        print("\n=== Evaluation (full images, published protocols) ===")
        R["tests"] = {n: ev.run(n, ds) for n, ds in data.tests.items()}
        R["tests"] = {k: v for k, v in R["tests"].items() if v}
        if cfg.tta:
            R["tests_tta"] = {n: ev.run(n, ds, tta=True) for n, ds in data.tests.items()}
        if data.tests:
            first = next(iter(data.tests))
            R["consistency"] = {"SILVANet (full)": footprint_consistency(model, data.tests[first], cfg, name=first)}
        save_json(R, os.path.join(cfg.run_dir, "results.json"))
    if cfg.mode in ("full", "eval", "explain"):
        R["explain"] = run_explainability(cfg, model, data)
    R["notes"] = data.notes
    save_json(R, os.path.join(cfg.run_dir, "results.json"))
    write_report(cfg)
    return R


def main(argv: Optional[Sequence[str]] = None, **overrides) -> Dict[str, Any]:
    cfg = parse_config(argv, **overrides)
    print(f"SILVANet | mode={cfg.mode} task={cfg.task} device={cfg.device} run_dir={cfg.run_dir}")
    return run(cfg)


if __name__ == "__main__":
    main()
