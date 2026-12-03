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
  6. DPDD/SIDD were never found: the generic scanner requires the literal folder 'train'
     ('train_c' in DPDD and no split folder in SIDD), and 16-bit DPDD PNGs were truncated
     by PIL.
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
import time
import warnings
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
    mode: str = "full"            # full | train | eval | explain | ablate | report | benchmark | smoke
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
    flta_overlap: bool = True
    ffn: str = "swffn"            # swffn | swffn_static | dffn_static | gdfn
    stft_patch: int = 8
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
    grad_checkpoint: bool = True  # per-block activation checkpointing (fits 256px patches on a 16 GB GPU)
    resume_from: str = ""         # Kaggle multi-session: path to a previous latest.pth (e.g. an attached output dataset)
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
    if cfg.amp_dtype == "bf16" or (cfg.amp_dtype == "auto" and torch.cuda.is_bf16_supported()):
        return True, torch.bfloat16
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
# 3. DATASET DISCOVERY + PAIRING (fixes: DPDD/SIDD never found, Test100 98/100 matched)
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
def gopro_samples(root: str, split: str) -> List[Sample]:
    if not os.path.isdir(root):
        return []
    split_dirs = [d for d, _ in dir_index(root, 4) if os.path.basename(d).lower() == split.lower()]
    for sd in sorted(split_dirs, key=len):
        b, s = child(sd, ["blur", "input", "degraded"]), child(sd, ["sharp", "target", "gt", "clean"])
        if b and s:
            out = pair_images(b, s, f"GoPro/{split}")
            if out:
                return out
        out = []
        for seq in sorted(os.listdir(sd)):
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
    if not os.path.isdir(root):
        return []
    cands = []
    for d, kids in dir_index(root, 5):
        low = d.lower()
        if "train" in os.path.basename(low):
            continue
        if ("blur" in kids and "sharp" in kids) or ("test" in kids and "gt" in kids):
            cands.append(d)
    for d in sorted(cands, key=lambda p: (0 if "test" in p.lower() else 1, len(p))):
        b, s = child(d, ["blur"]), child(d, ["sharp"])
        if not (b and s):
            b, s = child(d, ["test"]), child(d, ["gt"])
        out = pair_images(b, s, "HIDE") if b and s else []
        if out:
            return out
    return []


RAIN_TEST_SETS = ("Rain100H", "Rain100L", "Test100", "Test1200", "Test2800")


def rain_samples(root: str, split: str, subset: Optional[str] = None) -> List[Sample]:
    if not os.path.isdir(root):
        return []
    pairs_names = [("input", "target"), ("rain", "norain"), ("rainy", "gt"), ("data", "gt")]
    idx = dir_index(root, 7)
    if split == "train":
        cands = [d for d, kids in idx if any(a in kids and b in kids for a, b in pairs_names)
                 and "train" in d.lower().split(os.sep)[-4:] and not any(t.lower() in d.lower() for t in RAIN_TEST_SETS)]
        cands.sort(key=lambda p: (0 if "rain13k" in p.lower() else 1, len(p)))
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


def dpdd_samples(root: str, split: str, mode: str = "single") -> List[Sample]:
    """DPDD (dd_dp_dataset_png): {train,val,test}_{c,l,r}/{source,target}. 16-bit PNG."""
    if not os.path.isdir(root):
        return []
    for d, kids in sorted(dir_index(root, 6), key=lambda t: len(t[0])):
        if f"{split}_c" not in kids:
            continue
        c_dir = os.path.join(d, kids[f"{split}_c"])
        src, tgt = child(c_dir, ["source"]), child(c_dir, ["target"])
        if not (src and tgt):
            continue
        base = pair_images(src, tgt, f"DPDD/{split}")
        if mode == "single" or not base:
            return base
        l_dir = child(os.path.join(d, kids.get(f"{split}_l", "")), ["source"]) if f"{split}_l" in kids else None
        r_dir = child(os.path.join(d, kids.get(f"{split}_r", "")), ["source"]) if f"{split}_r" in kids else None
        if not (l_dir and r_dir):
            print("  [DPDD] dual-pixel views not found; falling back to single (center) view")
            return base
        ls, rs = list_images(l_dir), list_images(r_dir)
        strip = lambda p: re.sub(r"[_-]?[lr]$", "", os.path.splitext(os.path.basename(p))[0].lower())
        lmap, rmap = {strip(p): p for p in ls}, {strip(p): p for p in rs}
        out = []
        for s in base:
            k = strip(s.clean)
            if k in lmap and k in rmap:
                out.append(Sample((lmap[k], rmap[k]), s.clean, s.group))
        if len(out) < len(base) and len(ls) == len(rs) == len(base):
            out = [Sample((l, r), s.clean, s.group) for l, r, s in zip(ls, rs, base)]
        return out
    return []


def sidd_samples(root: str) -> List[Sample]:
    """SIDD Small/Medium sRGB: <scene>/NOISY_SRGB_xxx.PNG + GT_SRGB_xxx.PNG (no split folders)."""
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
    noisy = glob.glob(os.path.join(root, "**", "ValidationNoisyBlocksSrgb.mat"), recursive=True)
    gt = glob.glob(os.path.join(root, "**", "ValidationGtBlocksSrgb.mat"), recursive=True)
    return (noisy[0], gt[0]) if noisy and gt else None


def discover_root(cfg: Config, hint: str, probe, keywords: Sequence[str], label: str) -> Optional[str]:
    """Use the configured path if it holds data, else search kaggle_input_root (Kaggle moved
    datasets under /kaggle/input/datasets/<owner>/<slug>, which broke the hard-coded paths)."""
    if hint and os.path.isdir(hint) and probe(hint):
        return hint
    roots = []
    for r in (cfg.kaggle_input_root, os.path.dirname(hint.rstrip(os.sep)) if hint else ""):
        if r and os.path.isdir(r) and r not in roots:
            roots.append(r)
    tried = 0
    for r in roots:
        cands = [d for d, _ in dir_index(r, 6) if any(k in os.path.basename(d).lower() for k in keywords)]
        for d in sorted(cands, key=len)[:12]:
            tried += 1
            if probe(d):
                print(f"  [{label}] configured path missing/empty -> auto-discovered at {d}")
                return d
    return None


# ==============================================================================
# 4. DATASETS, SAMPLERS, SPLITS
# ==============================================================================
def _read_sample(s: Sample) -> Tuple[np.ndarray, np.ndarray]:
    deg = np.concatenate([read_image(p) for p in s.deg], axis=2) if len(s.deg) > 1 else read_image(s.deg[0])
    clean = read_image(s.clean)
    h, w = min(deg.shape[0], clean.shape[0]), min(deg.shape[1], clean.shape[1])
    return deg[:h, :w], clean[:h, :w]


def _dihedral_np(a: np.ndarray, k: int) -> np.ndarray:
    a = np.rot90(a, k % 4, axes=(0, 1))
    if k >= 4:
        a = a[:, ::-1]
    return a


class TrainCropDataset(Dataset):
    """Random aligned crops + 8-way dihedral augmentation (Restormer protocol)."""

    def __init__(self, samples: List[Sample], patch: int, name: str):
        self.samples, self.patch, self.name = samples, patch, name

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        deg, clean = _read_sample(self.samples[i])
        p = self.patch
        h, w = deg.shape[:2]
        if h < p or w < p:  # symmetric padding never fails, unlike torch reflect on tiny images
            ph, pw = max(0, p - h), max(0, p - w)
            deg = np.pad(deg, ((0, ph), (0, pw), (0, 0)), mode="symmetric")
            clean = np.pad(clean, ((0, ph), (0, pw), (0, 0)), mode="symmetric")
            h, w = deg.shape[:2]
        y, x = random.randint(0, h - p), random.randint(0, w - p)
        deg, clean = deg[y:y + p, x:x + p], clean[y:y + p, x:x + p]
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
    td = TaskData()
    tasks = ["deblur", "derain", "denoise", "defocus"] if cfg.task == "all_in_one" else [cfg.task]
    val_pool: List[Sample] = []
    patch0 = cfg.progressive[0][1]
    print(f"\n=== Data: task={cfg.task} ===")
    for t in tasks:
        if t == "deblur":
            root = discover_root(cfg, cfg.path_gopro, lambda d: len(gopro_samples(d, "test")) > 0, ["gopro"], "GoPro")
            tr = gopro_samples(root, "train") if (root and need_train) else []
            te = gopro_samples(root, "test") if root else []
            hroot = discover_root(cfg, cfg.path_hide, lambda d: len(hide_samples(d)) > 0, ["hide"], "HIDE")
            hide = hide_samples(hroot) if hroot else []
            if te:
                td.tests["GoPro"] = EvalDataset(_cap(te, cfg.max_test_images), "GoPro")
            if hide:
                td.tests["HIDE"] = EvalDataset(_cap(hide, cfg.max_test_images), "HIDE")
            print(f"  GoPro train={len(tr)} test={len(te)} | HIDE test={len(hide)} (zero-shot, never trained on)")
        elif t == "derain":
            root = discover_root(cfg, cfg.path_rain13k, lambda d: len(rain_samples(d, "test", "Rain100L")) > 0,
                                 ["rain"], "Rain13K")
            tr = rain_samples(root, "train") if (root and need_train) else []
            for sub in RAIN_TEST_SETS:
                s = rain_samples(root, "test", sub) if root else []
                if s:
                    td.tests[sub] = EvalDataset(_cap(s, cfg.max_test_images), sub)
                print(f"  {sub}: {len(s)} pairs")
            print(f"  Rain13K train={len(tr)}")
        elif t == "denoise":
            root = discover_root(cfg, cfg.path_sidd, lambda d: len(sidd_samples(d)) > 0 or sidd_val_mats(d) is not None,
                                 ["sidd"], "SIDD")
            allp = sidd_samples(root) if root else []
            mats = sidd_val_mats(root) if root else None
            if mats:
                td.tests["SIDD"] = MatBlockDataset(*mats)
                tr = allp
            else:
                # SIDD-Small has no test split: hold out whole scenes and flag it as non-standard
                tr, held = split_holdout(allp, max(8, len(allp) // 10), cfg.seed + 7)
                if held:
                    td.tests["SIDD"] = EvalDataset(held, "SIDD")
                    td.notes.append("SIDD: validation .mat blocks not found; reported on held-out SIDD-Small "
                                    "scenes (full images). Not comparable to the official 1280-block protocol.")
            print(f"  SIDD train={len(tr)} test={'1280 val blocks' if mats else len(td.tests.get('SIDD', []))}")
            if need_train and tr:
                tr, _held_val = split_holdout(tr, max(1, cfg.val_images // len(tasks)), cfg.seed)
                val_pool.extend(_held_val)
                tr = precrop_large(tr, os.path.join(cfg.work_dir, "cache_sidd_tiles"))
                td.train.append(TrainCropDataset(tr, patch0, t))
                continue
        elif t == "defocus":
            mode = cfg.dpdd_mode if cfg.task == "defocus" else "single"
            root = discover_root(cfg, cfg.path_dpdd, lambda d: len(dpdd_samples(d, "test")) > 0,
                                 ["dpdd", "dd_dp", "defocus", "dual"], "DPDD")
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
            td.notes.append(f"{t}: no training pairs found (check paths); task skipped for training.")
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
    on the image size, which removes one source of train/test inconsistency."""

    def __init__(self, c: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        xf = x.float()
        mu = xf.mean(1, keepdim=True)
        var = (xf - mu).pow(2).mean(1, keepdim=True)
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


# ==============================================================================
# 6. NOVEL COMPONENTS
# ==============================================================================
class OrientationField(nn.Module):
    """Multichannel (Di Zenzo) structure tensor -> dominant local orientation theta and coherence
    in [0,1]. Parameter-free and computed without gradients: a geometric prior, not a learned
    offset field, so it cannot collapse the way learned deformable offsets can."""

    def __init__(self, rho: float = 1.5):
        super().__init__()
        sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        self.register_buffer("sobel", torch.stack([sx, sx.t()]).unsqueeze(1), persistent=False)
        self.rho = rho

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=device_type_of(x), enabled=False):
            B, C, H, W = x.shape
            xf = safe_pad(x.float().reshape(B * C, 1, H, W), (1, 1, 1, 1))
            g = F.conv2d(xf, self.sobel).view(B, C, 2, H, W)
            gx, gy = g[:, :, 0], g[:, :, 1]
            J = torch.stack([(gx * gx).mean(1), (gy * gy).mean(1), (gx * gy).mean(1)], 1)
            J = gaussian_blur(J, self.rho)
            jxx, jyy, jxy = J[:, 0:1], J[:, 1:2], J[:, 2:3]
            theta = 0.5 * torch.atan2(2 * jxy, jxx - jyy)
            coh = torch.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)
        return theta, coh.clamp(0, 1)


class OrientationSteeredLineAttention(Capturable):
    """N1 (OSLA). Each head attends over K bilinearly sampled points on a line through the pixel.
    The line angle is theta(x) + h*pi/H_heads + learnable delta_h, where theta is the local
    structure orientation. Together the heads form a star neighbourhood that rotates with the
    image content. That suits motion-blur trajectories and rain streaks, which are oriented
    line processes that axis-aligned windows (Swin/NA) and fixed H/V strips (Stripformer)
    cannot follow. Cost is O(HW * K * C) rather than O(HW * k^2 * C), with cosine attention
    and a learnable temperature (fp16-safe, bounded logits)."""

    def __init__(self, dim: int, heads: int, samples: int = 7, dilation: int = 1,
                 steer: bool = True, fan: bool = True, rho: float = 1.5):
        super().__init__()
        self.heads, self.hd, self.K, self.dilation = heads, dim // heads, samples, dilation
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=False)
        self.qkv_dw = nn.Conv2d(dim * 3, dim * 3, 3, padding=1, groups=dim * 3, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.log_temp = nn.Parameter(torch.full((1, heads, 1, 1, 1), math.log(5.0)))
        self.rpb = nn.Parameter(torch.zeros(1, heads, samples, 1, 1))
        nn.init.trunc_normal_(self.rpb, std=0.02)
        phase = torch.arange(heads, dtype=torch.float32) * math.pi / heads if fan else torch.zeros(heads)
        self.register_buffer("phase", phase.view(1, heads, 1, 1), persistent=False)
        self.phase_delta = nn.Parameter(torch.zeros(1, heads, 1, 1))
        t = (torch.arange(samples, dtype=torch.float32) - (samples - 1) / 2.0) * dilation
        self.register_buffer("t", t.view(1, 1, samples, 1, 1), persistent=False)
        self.orient = OrientationField(rho) if steer else None
        self.extra_macs = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h, hd, K = self.heads, self.hd, self.K
        q, k, v = self.qkv_dw(self.qkv(x)).chunk(3, dim=1)
        if self.orient is not None:
            theta, coh = self.orient(x)
        else:
            theta, coh = x.new_zeros(B, 1, H, W, dtype=torch.float32), None
        ang = theta + self.phase + self.phase_delta                    # (B,h,H,W)
        dx, dy = torch.cos(ang).unsqueeze(2), torch.sin(ang).unsqueeze(2)
        ys = torch.arange(H, device=x.device, dtype=torch.float32).view(1, 1, 1, H, 1)
        xs = torch.arange(W, device=x.device, dtype=torch.float32).view(1, 1, 1, 1, W)
        px, py = xs + self.t * dx, ys + self.t * dy                     # (B,h,K,H,W)
        grid = torch.stack([(2 * px + 1) / W - 1, (2 * py + 1) / H - 1], dim=-1).view(B * h, K * H, W, 2)
        kv = torch.cat([k.reshape(B, h, hd, H, W), v.reshape(B, h, hd, H, W)], 2).reshape(B * h, 2 * hd, H, W)
        kv_s = F.grid_sample(kv.float(), grid, mode="bilinear", padding_mode="reflection", align_corners=False)
        kv_s = kv_s.view(B, h, 2 * hd, K, H, W)
        k_s, v_s = kv_s[:, :, :hd], kv_s[:, :, hd:]
        qn = F.normalize(q.float().reshape(B, h, hd, 1, H, W), dim=2)
        kn = F.normalize(k_s, dim=2)
        logits = (qn * kn).sum(2) * self.log_temp.clamp(max=math.log(100.0)).exp() + self.rpb   # (B,h,K,H,W)
        attn = logits.softmax(dim=2)
        out = (attn.unsqueeze(2) * v_s).sum(3).reshape(B, C, H, W)
        self.extra_macs = B * h * H * W * K * (hd * 2 + 4 * 2 * hd)
        if self.capture:
            reach = (attn * self.t.abs()).sum(2)                         # attended distance per head
            ent = -(attn * attn.clamp_min(1e-8).log()).sum(2) / math.log(K)
            self.stash(theta=theta, coherence=coh if coh is not None else torch.zeros_like(theta),
                       reach=reach, entropy=ent, angles=ang, t=self.t.flatten())
        return self.proj(out.to(x.dtype))


class FootprintLockedTransposedAttention(Capturable):
    """N2 (FLTA). Restormer's transposed (channel-covariance) attention, but each C_h x C_h
    attention matrix is estimated on a fixed spatial footprint (win x win, stride win/2). The
    outputs are blended with a periodic-Hann partition of unity, which sums to exactly 1 at 50%
    overlap, so the result is seamless. The statistics have the same support during training and
    on full-resolution test images, which removes Restormer's train-test inconsistency by
    construction (TLC reports that inconsistency costs Restormer 0.65 dB on GoPro).
    `global_mode=True` is Restormer's MDTA itself and serves as the ablation baseline."""

    def __init__(self, dim: int, heads: int, window: int = 16, overlap: bool = True, global_mode: bool = False):
        super().__init__()
        self.heads, self.hd, self.window, self.overlap, self.global_mode = heads, dim // heads, window, overlap, global_mode
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=False)
        self.qkv_dw = nn.Conv2d(dim * 3, dim * 3, 3, padding=1, groups=dim * 3, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.temperature = nn.Parameter(torch.ones(1, heads, 1, 1))
        w1 = hann_periodic(window) if overlap else torch.ones(window)
        self.register_buffer("blend", torch.outer(w1, w1).reshape(-1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h, hd = self.heads, self.hd
        qkv = self.qkv_dw(self.qkv(x))
        if self.global_mode:  # Restormer MDTA
            q, k, v = (t.reshape(B, h, hd, H * W) for t in qkv.chunk(3, dim=1))
            q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
            attn = ((q @ k.transpose(-2, -1)) * self.temperature).softmax(-1)
            out = (attn @ v).reshape(B, C, H, W)
            if self.capture:
                ent = -(attn * attn.clamp_min(1e-8).log()).sum(-1).mean((1, 2)) / math.log(hd)
                self.stash(entropy=ent.view(B, 1, 1).expand(B, 2, 2))
            return self.proj(out)
        w = self.window
        pads, Hp, Wp, s = footprint_geometry(H, W, w, self.overlap)
        qkv = safe_pad(qkv, pads)
        cols = F.unfold(qkv, w, stride=s)                                # (B, 3C*w*w, L)
        L = cols.shape[-1]
        cols = cols.view(B, 3, h, hd, w * w, L).permute(0, 5, 1, 2, 3, 4)  # (B,L,3,h,hd,w*w)
        q, k, v = cols[:, :, 0], cols[:, :, 1], cols[:, :, 2]
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        attn = ((q @ k.transpose(-2, -1)) * self.temperature.view(1, 1, h, 1, 1)).softmax(-1)  # (B,L,h,hd,hd)
        out = attn @ v                                                    # (B,L,h,hd,w*w)
        blend = self.blend.to(out.dtype)
        out = (out * blend).permute(0, 2, 3, 4, 1).reshape(B, C * w * w, L)
        out = F.fold(out, (Hp, Wp), w, stride=s) / fold_normalizer(Hp, Wp, w, s, blend, f"flta{int(self.overlap)}").to(out.dtype)
        out = out[..., pads[2]:pads[2] + H, pads[0]:pads[0] + W]
        if self.capture:
            nH, nW = (Hp - w) // s + 1, (Wp - w) // s + 1
            ent = -(attn * attn.clamp_min(1e-8).log()).sum(-1).mean((2, 3)) / math.log(max(hd, 2))
            self.stash(entropy=ent.view(B, nH, nW))
        return self.proj(out)


class STFTWienerGate(Capturable):
    """N3 core. Overlapping windowed 2D STFT (sqrt-Hann analysis and synthesis, 50% overlap,
    so analysis*synthesis = Hann sums to 1: perfect reconstruction). Each channel, frequency and
    patch gets a scale-invariant learned Wiener gain

        G = |X|^2 / (|X|^2 + lambda_cf * E_patch,c) * exp(beta_cf),   DC passes with exp(beta)

    where E is the patch's AC energy. G is invariant to feature scaling, bounded, and adapts to
    content. The boost exp(beta_cf) lets the gate re-amplify frequency bands that blur
    attenuated, which a pure Wiener *denoiser* (G <= 1) cannot do. Modes:
        adaptive=True,  overlap=True  -> SW-FFN (ours)
        adaptive=False, overlap=True  -> static spectral weights with WOLA (ablation)
        adaptive=False, overlap=False -> FFTformer-DFFN-style static weights on non-overlapping
                                         patches (closest prior art, ablation)
    Runs in fp32 with autocast disabled: ComplexHalf is experimental and was a NaN source in v2."""

    def __init__(self, channels: int, patch: int = 8, adaptive: bool = True, overlap: bool = True):
        super().__init__()
        self.P, self.adaptive, self.overlap = patch, adaptive, overlap
        P, Pf = patch, patch // 2 + 1
        w1 = hann_periodic(P).sqrt() if overlap else torch.ones(P)
        self.register_buffer("win", torch.outer(w1, w1), persistent=False)
        # lambda=0.01 -> near-identity at init (v3.0 used 0.1, which acted as a strong low-pass prior)
        self.lam_raw = nn.Parameter(torch.full((channels, P, Pf), math.log(math.expm1(0.01))))
        self.beta = nn.Parameter(torch.zeros(channels, P, Pf))
        dc = torch.zeros(P, Pf)
        dc[0, 0] = 1.0
        self.register_buffer("dc_mask", dc, persistent=False)
        fy = torch.fft.fftfreq(P).abs().view(P, 1)
        fx = torch.fft.rfftfreq(P).view(1, Pf)
        self.register_buffer("radius", (torch.sqrt(fx ** 2 + fy ** 2) / math.sqrt(0.5)).clamp(max=1.0), persistent=False)
        self.extra_macs = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        with torch.autocast(device_type=device_type_of(x), enabled=False):
            x = x.float()
            B, C, H, W = x.shape
            P = self.P
            pads, Hp, Wp, s = footprint_geometry(H, W, P, self.overlap)
            cols = F.unfold(safe_pad(x, pads), P, stride=s)              # (B, C*P*P, L)
            L = cols.shape[-1]
            patches = cols.view(B, C, P, P, L) * self.win.view(1, 1, P, P, 1)
            X = torch.fft.rfft2(patches, dim=(2, 3))                    # (B,C,P,Pf,L)
            gain = self.beta.clamp(-4.0, 4.0).exp().view(1, C, P, -1, 1)
            if self.adaptive:
                pw = X.real ** 2 + X.imag ** 2
                ac = pw * (1.0 - self.dc_mask.view(1, 1, P, -1, 1))
                E = ac.sum((2, 3), keepdim=True) / (P * (P // 2 + 1) - 1) + 1e-8
                lam = F.softplus(self.lam_raw).view(1, C, P, -1, 1)
                G = pw / (pw + lam * E)
                dcm = self.dc_mask.view(1, 1, P, -1, 1)
                G = G * (1.0 - dcm) + dcm
                gain = G * gain
            Y = X * gain
            y = torch.fft.irfft2(Y, s=(P, P), dim=(2, 3)) * self.win.view(1, 1, P, P, 1)
            y = F.fold(y.reshape(B, C * P * P, L), (Hp, Wp), P, stride=s)
            y = y / fold_normalizer(Hp, Wp, P, s, self.win.reshape(-1) ** 2, f"stft{int(self.overlap)}")
            y = y[..., pads[2]:pads[2] + H, pads[0]:pads[0] + W]
            self.extra_macs = int(B * C * L * (2 * 1.25 * P * P * math.log2(P * P) + 6 * P * (P // 2 + 1)))
            if self.capture:
                g = gain.expand(B, C, P, gain.shape[3], L) if gain.shape[0] == 1 else gain
                nH, nW = (Hp - P) // s + 1, (Wp - P) // s + 1
                r = self.radius
                bands = []
                for lo, hi in ((1e-6, 0.3), (0.3, 0.65), (0.65, 1.01)):
                    m = ((r > lo) & (r <= hi)).float().view(1, 1, P, -1, 1)
                    bands.append(((g * m).sum((2, 3)) / m.sum()).mean(1).view(B, nH, nW))
                self.stash(spectrum=g.mean((0, 1, 4)), bands=torch.stack(bands, 1), radius=r)
        return y.to(dt)


class GatedFFN(nn.Module):
    """Restormer's GDFN skeleton. With an STFTWienerGate on the VALUE branch it becomes SW-FFN
    ('dual-domain' gating): a spatial GELU gate times a spectrally Wiener-filtered value."""

    def __init__(self, dim: int, expansion: float = 2.66, spectral: str = "none", patch: int = 8):
        super().__init__()
        hidden = int(dim * expansion)
        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=False)
        self.dw = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2, bias=False)
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=False)
        self.spectral = None
        if spectral == "swffn":
            self.spectral = STFTWienerGate(hidden, patch, adaptive=True, overlap=True)
        elif spectral == "swffn_static":
            self.spectral = STFTWienerGate(hidden, patch, adaptive=False, overlap=True)
        elif spectral == "dffn_static":
            self.spectral = STFTWienerGate(hidden, patch, adaptive=False, overlap=False)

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


def build_mixer(kind: str, dim: int, level: int, block_idx: int, cfg: Config) -> nn.Module:
    heads = cfg.heads[level]
    if kind == "osla":
        h = heads
        while h < 4 and dim % (h * 2) == 0:   # at least 4 orientations in the fan
            h *= 2
        dil = cfg.osla_dilations[(block_idx // 2) % len(cfg.osla_dilations)]
        return OrientationSteeredLineAttention(dim, h, cfg.osla_samples, dil, cfg.osla_steer, cfg.osla_fan, cfg.osla_rho)
    if kind == "flta":
        return FootprintLockedTransposedAttention(dim, heads, cfg.flta_windows[level], cfg.flta_overlap)
    if kind == "mdta":
        return FootprintLockedTransposedAttention(dim, heads, global_mode=True)
    if kind == "kl_dina":
        return LegacyKLDiNA(dim, max(heads, 2) if dim % max(heads, 2) == 0 else heads, 7, (1, 2, 4)[block_idx % 3])
    raise ValueError(f"unknown mixer {kind}")


def build_fusion(kind: str, c: int) -> nn.Module:
    return {"lqc": lambda: QuadratureCoherenceFusion(c), "add": FusionAdd, "concat": lambda: FusionConcat(c),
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
            blocks = []
            for i in range(n):
                mixer = build_mixer(mixer_kind_for(cfg, i), d[lv], lv, i, cfg)
                ffn = GatedFFN(d[lv], cfg.ffn_expansion, cfg.ffn if cfg.ffn != "gdfn" else "none", cfg.stft_patch)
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


class Trainer:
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
        self.history: Dict[str, List[Dict[str, float]]] = {"train": [], "val": []}
        if cfg.resume:
            self._resume()

    # ---- schedule ----
    def lr_at(self, it: int) -> float:
        c = self.cfg
        if it < c.warmup_iters:
            return c.lr * (it + 1) / c.warmup_iters
        prog = (it - c.warmup_iters) / max(1, c.total_iters - c.warmup_iters)
        return c.min_lr + 0.5 * (c.lr - c.min_lr) * (1 + math.cos(math.pi * min(1.0, prog)))

    def stage_at(self, it: int) -> Tuple[int, int, int, int]:
        fr = [f for f, _, _ in self.cfg.progressive]
        tot = sum(fr)
        end = 0
        for i, (f, p, b) in enumerate(self.cfg.progressive):
            end = int(round(self.cfg.total_iters * sum(fr[: i + 1]) / tot))
            if it < end or i == len(fr) - 1:
                return i, p, b, max(end, it + 1)
        raise RuntimeError

    def _loader(self, patch: int, batch: int, n_iters: int, seed: int) -> DataLoader:
        for ds in self.data.train:
            ds.patch = patch
        concat = torch.utils.data.ConcatDataset(self.data.train)
        sampler = BalancedInfiniteSampler([len(d) for d in self.data.train], n_iters * batch, seed)
        kw = dict(num_workers=self.cfg.num_workers, pin_memory=self.dev.type == "cuda", drop_last=True)
        if self.cfg.num_workers > 0:
            kw["prefetch_factor"] = 4
        return DataLoader(concat, batch_size=batch, sampler=sampler, **kw)

    # ---- checkpoints ----
    def _save(self, name: str, ema_only: bool = False, val: Optional[float] = None):
        path = os.path.join(self.run_dir, name)
        state = {"model": self.ema.shadow.state_dict(), "iter": self.it, "val_psnr": val,
                 "config": asdict(self.cfg)} if ema_only else {
            "model": self.model.state_dict(), "ema": self.ema.shadow.state_dict(), "ema_updates": self.ema.updates,
            "opt": self.opt.state_dict(), "scaler": self.scaler.state_dict(), "iter": self.it, "best": self.best,
            "history": self.history, "config": asdict(self.cfg)}
        try:
            torch.save(state, path + ".tmp")
            os.replace(path + ".tmp", path)
        except OSError as e:
            print(f"  WARNING: could not save {path}: {e}")

    def _resume(self):
        p = os.path.join(self.run_dir, "latest.pth")
        src = self.cfg.resume_from
        if not os.path.exists(p) and src and os.path.exists(src):
            shutil.copy(src, p)  # read-only Kaggle inputs -> writable run dir
            best = os.path.join(os.path.dirname(src), "best_ema.pth")
            if os.path.exists(best):
                shutil.copy(best, os.path.join(self.run_dir, "best_ema.pth"))
            print(f"Copied checkpoint from {src}")
        if not os.path.exists(p):
            return
        try:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            self.model.load_state_dict(ck["model"])
            self.ema.shadow.load_state_dict(ck["ema"])
            self.ema.updates = ck.get("ema_updates", 0)
            self.opt.load_state_dict(ck["opt"])
            self.scaler.load_state_dict(ck["scaler"])
            self.it, self.best, self.history = ck["iter"], ck["best"], ck["history"]
            print(f"Resumed {p}: iter {self.it}/{self.cfg.total_iters}, best val PSNR {self.best:.2f}")
        except Exception as e:
            print(f"  WARNING: resume failed ({str(e)[:200]}); training from scratch.")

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

    def train(self):
        c = self.cfg
        if self.it >= c.total_iters:
            print(f"\nCheckpoint is already at iteration {self.it} >= total_iters={c.total_iters}: nothing to train.\n"
                  f"(v2 silently skipped training in exactly this situation: 'Resumed from epoch 393' with epochs=15.)\n"
                  f"Raise --total_iters to continue training.")
            return
        if not self.data.train:
            print("\nNo training data found; skipping training.")
            return
        print(f"\n=== Training {c.run_name}: iters {self.it}->{c.total_iters}, AMP={self.use_amp} ({self.amp_dtype}) ===")
        if self.dev.type == "cuda":
            torch.backends.cudnn.benchmark = True
        self.model.train()
        bad_steps, t_last, n_since = 0, time.time(), 0
        while self.it < c.total_iters:
            si, patch, batch, end = self.stage_at(self.it)
            loader = self._loader(patch, batch, end - self.it, c.seed + self.it)
            pbar = tqdm(total=end - self.it, desc=f"stage{si} p{patch} b{batch}", leave=False)
            for deg, clean in loader:
                deg, clean = deg.to(self.dev, non_blocking=True), clean.to(self.dev, non_blocking=True)
                lr = self.lr_at(self.it)
                for g in self.opt.param_groups:
                    g["lr"] = lr
                with torch.autocast(device_type=self.dev.type, dtype=self.amp_dtype, enabled=self.use_amp):
                    pred, aux = self.model(deg, return_aux=True)
                loss, logs = self.criterion(pred, clean, aux)
                self.opt.zero_grad(set_to_none=True)
                if not torch.isfinite(loss):
                    bad_steps += 1
                    if bad_steps > 20:
                        raise RuntimeError("20 consecutive non-finite losses: aborting (inspect lr / data).")
                    continue
                bad_steps = 0
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.opt)
                if c.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.main_params, c.grad_clip)
                    if self.head_params:
                        torch.nn.utils.clip_grad_norm_(self.head_params, 1.0)
                self.scaler.step(self.opt)
                self.scaler.update()
                self.ema.update(self.model)
                self.it += 1
                n_since += 1
                if pbar is not None and hasattr(pbar, "update"):
                    pbar.update(1)
                if self.it % c.log_every == 0 or self.it == 1:
                    with torch.no_grad():
                        bpsnr = float(psnr_t(pred.detach().float().clamp(0, 1), clean).mean())
                    dt = time.time() - t_last
                    rec = dict(iter=self.it, lr=lr, loss=float(loss.detach()), psnr_batch=bpsnr,
                               it_per_s=n_since / max(dt, 1e-6), patch=patch, batch=batch, **logs)
                    self.history["train"].append(rec)
                    t_last, n_since = time.time(), 0
                    if hasattr(pbar, "set_postfix"):
                        pbar.set_postfix(loss=f"{rec['loss']:.4f}", psnr=f"{bpsnr:.2f}", lr=f"{lr:.1e}")
                if self.it % c.val_every == 0 or self.it == c.total_iters:
                    v = self.validate()
                    self.model.train()
                    self.history["val"].append(dict(iter=self.it, psnr=v))
                    print(f"  [iter {self.it}] val PSNR (EMA, held-out train images) = {v:.3f} dB")
                    if v > self.best:
                        self.best = v
                        self._save("best_ema.pth", ema_only=True, val=v)
                    save_json(self.history, os.path.join(self.run_dir, "history.json"))
                if self.it % c.ckpt_every == 0:
                    self._save("latest.pth")
                if self.it >= end:
                    break
            if hasattr(pbar, "close"):
                pbar.close()
        self._save("latest.pth")
        if not os.path.exists(os.path.join(self.run_dir, "best_ema.pth")):
            self._save("best_ema.pth", ema_only=True)
        save_json(self.history, os.path.join(self.run_dir, "history.json"))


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
                _imshow(ax[r, 0], _np_img(base[0]), f"{n}\nsampling lines (head 0: red, head H/2: cyan)")
                step = max(1, fh // 8)
                ang = m["angles"][0].numpy()
                t = m["t"].numpy()
                nh = ang.shape[0]
                for yy in range(step // 2, fh, step):
                    for xx in range(step // 2, fw, step):
                        for hh, col in ((0, "r"), (nh // 2, "c")):
                            a = ang[hh, yy, xx]
                            px = (xx + t * math.cos(a) + 0.5) * scale
                            py = (yy + t * math.sin(a) + 0.5) * scale
                            ax[r, 0].plot(px, py, "-", color=col, lw=0.8, alpha=0.9)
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
        tables.append(("Complexity. MACs count convolutions, matmuls and einsums (FlopCounterMode) plus analytic FFT, "
                       "grid-sample and attention products. *v2 thop lower bound. Latency at batch 1 on the evaluation GPU.",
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
    "FLTA w/o overlap blending": {"flta_overlap": False},
    "SW-FFN -> GDFN (Restormer)": {"ffn": "gdfn"},
    "SW-FFN w/o Wiener adaptivity": {"ffn": "swffn_static"},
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
                                   run_name=f"{cfg.run_name}_abl_{_slug(name)}", tta=False)
        print(f"\n######## ablation: {name}  {over}")
        set_seed(cfg.seed, cfg.deterministic)
        model = SILVANet(acfg).to(acfg.device)
        comp = benchmark(model, acfg, quick=True)
        Trainer(acfg, model, data, acfg.run_dir).train()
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
        cfg, **tiny_overrides(), mode="full", task="deblur", device="cpu", kaggle_input_root=root,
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
def run(cfg: Config) -> Dict[str, Any]:
    set_seed(cfg.seed, cfg.deterministic)
    ensure_dir(cfg.run_dir)
    if cfg.mode == "smoke":
        return run_smoke(cfg)
    if cfg.mode == "report":
        write_report(cfg)
        return {}
    if cfg.mode == "ablate":
        store = run_ablations(cfg)
        write_report(cfg)
        return store
    save_json(asdict(cfg), os.path.join(cfg.run_dir, "config.json"))
    need_train = cfg.mode in ("full", "train")
    data = build_task_data(cfg, need_train=need_train)
    model = SILVANet(cfg).to(cfg.device)
    R: Dict[str, Any] = load_json(os.path.join(cfg.run_dir, "results.json"), {}) or {}
    R["config"] = asdict(cfg)
    R["complexity"] = benchmark(model, cfg, quick=cfg.mode == "train")
    if cfg.mode == "benchmark":
        save_json(R, os.path.join(cfg.run_dir, "results.json"))
        return R
    if need_train:
        Trainer(cfg, model, data, cfg.run_dir).train()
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
