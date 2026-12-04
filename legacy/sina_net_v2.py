"""
SINA-Net v2: Spectro-Information Neighborhood Attention U-Net for Image Restoration.

This is a bug-fixed, re-architected evolution of the original flat SINA-Net.
It keeps the exact same core building blocks the original model introduced
(CohenClassSpectralWienerUnit, KLDivergenceGuidedDiNA, DualGatedFeedForward)
but places them inside a 4-level U-Net (encoder/bottleneck/decoder), which is
the design every strong recent restoration baseline (Restormer, NAFNet,
DiNAT-IR) actually uses, and adds ONE new architectural contribution:
SpectralCoherenceGatedFusion, a skip-connection fusion module that gates the
encoder contribution by the local magnitude-squared spectral coherence
between the encoder and decoder branches (computed with the same
analytic-signal machinery the Wiener unit already uses), instead of a plain
add/concat skip.

See the accompanying chat message for the full bug list, the before/after
performance analysis, and the reasoning for going hierarchical.

Fully realized end-to-end framework:
- Targeted GoPro loader matching exact structure (Gopro -> train/test -> blur & sharp).
- Targeted HIDE loader matching explicit blur/sharp root structure (test-only, see notes).
- Targeted Rain13K loader matching exact structure (train -> train -> Rain13K -> input & target).
- Independent custom paths for every dataset (Kaggle read-only safe).
- Explicit no-download enforcement for all datasets (bypassing dead/gated academic links).
- Aggressive recursive paired-image scanner for all other datasets.
- Balanced merging for multi-task training without domain dominance.
- pyiqa-powered composite loss (L1, LPIPS, SSIM) and evaluation metrics.
- Comprehensive benchmarking (Parameters, GFLOPs, Inference Speed) with an explicit
  caveat about what thop does and does not count for this architecture.
- Automated explainable inference across all standard benchmarks.
"""

import os
import time
import math
import glob
import random
import urllib.request
import urllib.error
import tarfile
import zipfile
import ssl
from typing import Sequence, Optional, List, Tuple
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset, Subset
import torchvision
import torchvision.transforms.functional as TF
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# External dependencies: pip install pyiqa thop gdown
import pyiqa
from thop import profile
import gdown


# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
@dataclass
class Config:
    # System
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42
    use_amp: bool = True  # mixed precision: the single biggest free training-time win here

    # Custom Dataset Paths (Point directly to your Kaggle / local directories)
    path_gopro: str = "/kaggle/input/datasets/jishnuparayilshibu/a-curated-list-of-image-deblurring-datasets/DBlur/Gopro"
    path_hide: str = "/kaggle/input/datasets/jishnuparayilshibu/a-curated-list-of-image-deblurring-datasets/DBlur/HIDE"
    path_dpdd: str = "/kaggle/input/dpdd-dataset"
    path_rain13k: str = "/kaggle/input/datasets/quangtrnminh/rain13kdataset"
    path_sidd: str = "/kaggle/input/sidd-small-srgb-only"

    # Dataloader
    batch_size: int = 3
    num_workers: int = 4
    patch_size: int = 128  # MUST be divisible by 8 (three 2x downsamples in the U-Net)
    val_fraction: float = 0.03  # carved out of TRAIN, never from the official test split (see notes)

    # Model Architecture (hierarchical: index 0 = finest/full-res, -1 = bottleneck)
    in_channels: int = 3
    out_channels: int = 3
    dims: Sequence[int] = (48, 96, 192, 384)
    enc_blocks: Sequence[int] = (2, 3, 3)      # levels 0,1,2 (encoder, pre-bottleneck)
    bottleneck_blocks: int = 4                  # level 3
    dec_blocks: Sequence[int] = (3, 3, 2)      # levels 2,1,0 (decoder, mirrored)
    refinement_blocks: int = 2
    num_heads: int = 8
    dilation_cycle: Sequence[int] = (1, 2, 4)
    attn_kernel_size: int = 7
    # Only levels >= 1 (i.e. resolution already halved at least once) run the
    # expensive Wiener + neighborhood-attention block; level 0 (full res) uses
    # a cheap depthwise-conv "LocalBlock" instead. This is the main lever that
    # fixes the 296 ms/image problem in the original flat model (see notes).
    global_block_min_level: int = 1

    # Training
    epochs: int = 15
    lr: float = 2e-4
    max_grad_norm: float = 1.0
    checkpoint_dir: str = "./models"
    resume_training: bool = True

    # Loss Weights
    lambda_l1: float = 1.0
    lambda_lpips: float = 0.1
    lambda_ssim: float = 0.5

    # Inference
    output_dir: str = "./inferences"
    save_interpretability_maps: bool = True
    num_visualization_samples: int = 3

    def __post_init__(self):
        assert self.patch_size % 8 == 0, "patch_size must be divisible by 8 (3 downsamples in the U-Net)."
        for d in self.dims:
            assert d % self.num_heads == 0, f"dim {d} not divisible by num_heads {self.num_heads}."
        assert len(self.dims) == 4, "This U-Net is wired for exactly 4 levels (3 encoder + bottleneck)."
        assert len(self.enc_blocks) == 3 and len(self.dec_blocks) == 3


# ==============================================================================
# 2. DATASET PIPELINE (Dedicated Parsers & Local Enforcement)
# ==============================================================================
class ImageRestorationDataset(Dataset):
    """
    Loads paired image datasets for image restoration.

    Bug fixes vs. the original version:
      * Paired random-crop/flip augmentation no longer reseeds the GLOBAL torch
        RNG per sample (`torch.random.seed()` both consumed OS entropy AND
        clobbered global reproducibility, defeating `Config.seed`). It now uses
        `transforms.RandomCrop.get_params` + `torchvision.transforms.functional`
        to apply an identical, independently-drawn crop/flip to both images.
      * Images smaller than `patch_size` no longer crash RandomCrop/CenterCrop;
        they are reflect-padded up to at least `patch_size` first.
    """

    DATASET_MIRRORS = {}

    def __init__(self, dataset_path: str, task: str, split: str = 'train', subset: str = None, patch_size: int = 128):
        self.root_dir = dataset_path
        self.task = task
        self.split = split
        self.patch_size = patch_size

        self.degraded_paths = []
        self.clean_paths = []

        try:
            os.makedirs(self.root_dir, exist_ok=True)
        except OSError:
            pass

        if self.task.lower() == "gopro":
            self._map_gopro_paths(split)
        elif self.task.lower() == "hide":
            self._map_hide_paths(split)
        elif self.task.lower() in ["rain13k", "rain"]:
            self._map_rain13k_paths(split, subset)
        else:
            self._map_generic_paths(subset)

        if len(self.degraded_paths) == 0 and self.task in self.DATASET_MIRRORS:
            self._ensure_data_exists()
            self._map_generic_paths(subset)

        if len(self.degraded_paths) == 0:
            print(f"WARNING: No valid image pairs found for {task} ({split}" + (f", {subset}" if subset else "") + f"). "
                  f"Please verify the dataset is extracted properly in '{self.root_dir}'.")

    # ------------------------------------------------------------------
    # Paired augmentation (bug-fixed: no global RNG reseeding, no crash on
    # images smaller than patch_size).
    # ------------------------------------------------------------------
    def _pad_if_needed(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        pad_w = max(0, self.patch_size - w)
        pad_h = max(0, self.patch_size - h)
        if pad_w == 0 and pad_h == 0:
            return img
        # reflect padding avoids introducing flat/black borders that would
        # bias the restoration loss near image edges
        return TF.pad(img, [0, 0, pad_w, pad_h], padding_mode="reflect")

    def _paired_transform(self, degraded_img: Image.Image, clean_img: Image.Image):
        degraded_img = self._pad_if_needed(degraded_img)
        clean_img = self._pad_if_needed(clean_img)

        if self.split == 'train':
            i, j, h, w = transforms.RandomCrop.get_params(degraded_img, output_size=(self.patch_size, self.patch_size))
            degraded_img = TF.crop(degraded_img, i, j, h, w)
            clean_img = TF.crop(clean_img, i, j, h, w)
            if random.random() < 0.5:
                degraded_img = TF.hflip(degraded_img)
                clean_img = TF.hflip(clean_img)
            if random.random() < 0.5:
                degraded_img = TF.vflip(degraded_img)
                clean_img = TF.vflip(clean_img)
        else:
            degraded_img = TF.center_crop(degraded_img, [self.patch_size, self.patch_size])
            clean_img = TF.center_crop(clean_img, [self.patch_size, self.patch_size])

        return TF.to_tensor(degraded_img), TF.to_tensor(clean_img)

    # ------------------------------------------------------------------
    # Dataset-specific path mappers (unchanged logic from the original file;
    # these are I/O heuristics, not architectural, and were not the source
    # of the reported quality/speed problems).
    # ------------------------------------------------------------------
    def _map_rain13k_paths(self, split: str, subset: str = None):
        self.degraded_paths = []
        self.clean_paths = []
        if not os.path.exists(self.root_dir):
            return

        input_dir = None
        target_dir = None

        if split == 'train':
            candidate_paths = [
                os.path.join(self.root_dir, "train", "train", "Rain13K"),
                os.path.join(self.root_dir, "train", "Rain13K"),
                os.path.join(self.root_dir, "Rain13K"),
            ]
            for cand in candidate_paths:
                inp = os.path.join(cand, "input")
                tgt = os.path.join(cand, "target")
                if os.path.isdir(inp) and os.path.isdir(tgt):
                    input_dir, target_dir = inp, tgt
                    break
            if not input_dir:
                for root, dirs, _ in os.walk(self.root_dir):
                    d_lower = [d.lower() for d in dirs]
                    if "input" in d_lower and "target" in d_lower:
                        parts = root.lower().split(os.sep)
                        if "train" in parts:
                            for d in dirs:
                                if d.lower() == "input": input_dir = os.path.join(root, d)
                                if d.lower() == "target": target_dir = os.path.join(root, d)
                            break
        else:
            target_sub = subset.lower() if subset else "test"
            for root, dirs, _ in os.walk(self.root_dir):
                parts = root.lower().split(os.sep)
                if "test" in parts and (target_sub in parts or target_sub in [d.lower() for d in dirs]):
                    d_lower = [d.lower() for d in dirs]
                    if "input" in d_lower and "target" in d_lower:
                        for d in dirs:
                            if d.lower() == "input": input_dir = os.path.join(root, d)
                            if d.lower() == "target": target_dir = os.path.join(root, d)
                        break
                    elif "rain" in d_lower and "norain" in d_lower:
                        for d in dirs:
                            if d.lower() == "rain": input_dir = os.path.join(root, d)
                            if d.lower() == "norain": target_dir = os.path.join(root, d)
                        break

        if not input_dir and subset:
            for root, dirs, _ in os.walk(self.root_dir):
                if subset.lower() in root.lower().split(os.sep):
                    d_lower = [d.lower() for d in dirs]
                    if "input" in d_lower and "target" in d_lower:
                        for d in dirs:
                            if d.lower() == "input": input_dir = os.path.join(root, d)
                            if d.lower() == "target": target_dir = os.path.join(root, d)
                        break

        if input_dir and target_dir:
            exts = ("*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG")
            inputs, targets = [], []
            for ext in exts:
                inputs.extend(glob.glob(os.path.join(input_dir, "**", ext), recursive=True))
                targets.extend(glob.glob(os.path.join(target_dir, "**", ext), recursive=True))
            inputs, targets = sorted(inputs), sorted(targets)
            target_base_map = {os.path.basename(f): f for f in targets}
            matched_in, matched_tgt = [], []
            for inp_file in inputs:
                base = os.path.basename(inp_file)
                if base in target_base_map:
                    matched_in.append(inp_file)
                    matched_tgt.append(target_base_map[base])

            if matched_in:
                self.degraded_paths, self.clean_paths = matched_in, matched_tgt
                desc = subset if subset else split
                print(f"Successfully loaded Rain13K [{desc}]: {len(self.degraded_paths)} pairs matched.")
                return
            elif len(inputs) == len(targets) and len(inputs) > 0:
                self.degraded_paths, self.clean_paths = inputs, targets
                desc = subset if subset else split
                print(f"Successfully loaded Rain13K [{desc}]: {len(self.degraded_paths)} pairs (by index).")
                return

    def _map_hide_paths(self, split: str):
        """
        HIDE has no official train split of its own: in the deblurring literature
        it is used purely as a zero-shot cross-dataset TEST set for models trained
        on GoPro. We keep the loader generic (it will happily return pairs for any
        `split` value passed in, since the directory itself carries no train/test
        distinction), but `main()` below now only ever instantiates it with
        split='test' so results stay comparable to the published baselines in
        `print_paper_tables`.
        """
        self.degraded_paths, self.clean_paths = [], []
        if not os.path.exists(self.root_dir):
            return

        blur_dir = sharp_dir = None
        if os.path.isdir(os.path.join(self.root_dir, "blur")) and os.path.isdir(os.path.join(self.root_dir, "sharp")):
            blur_dir = os.path.join(self.root_dir, "blur")
            sharp_dir = os.path.join(self.root_dir, "sharp")
        else:
            for root, dirs, files in os.walk(self.root_dir):
                if "blur" in (d.lower() for d in dirs) and "sharp" in (d.lower() for d in dirs):
                    for d in dirs:
                        if d.lower() == "blur": blur_dir = os.path.join(root, d)
                        if d.lower() == "sharp": sharp_dir = os.path.join(root, d)
                    break

        if blur_dir and sharp_dir:
            exts = ("*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG")
            blurs, sharps = [], []
            for ext in exts:
                blurs.extend(glob.glob(os.path.join(blur_dir, "**", ext), recursive=True))
                sharps.extend(glob.glob(os.path.join(sharp_dir, "**", ext), recursive=True))
            blurs, sharps = sorted(blurs), sorted(sharps)
            sharp_base_map = {os.path.basename(f): f for f in sharps}
            matched_b, matched_s = [], []
            for b in blurs:
                base = os.path.basename(b)
                if base in sharp_base_map:
                    matched_b.append(b)
                    matched_s.append(sharp_base_map[base])
            if matched_b:
                self.degraded_paths, self.clean_paths = matched_b, matched_s
                print(f"Successfully loaded HIDE [{split}]: {len(self.degraded_paths)} pairs matched.")
                return
            elif len(blurs) == len(sharps) and len(blurs) > 0:
                self.degraded_paths, self.clean_paths = blurs, sharps
                print(f"Successfully loaded HIDE [{split}]: {len(self.degraded_paths)} pairs (by index).")
                return

    def _map_gopro_paths(self, split: str):
        self.degraded_paths, self.clean_paths = [], []
        if not os.path.exists(self.root_dir):
            return

        target_split = 'test' if split == 'val' else split
        candidate_bases = [
            self.root_dir,
            os.path.join(self.root_dir, "Gopro"),
            os.path.join(self.root_dir, "gopro"),
            os.path.join(self.root_dir, "GOPRO"),
            os.path.join(self.root_dir, "GOPRO_Large"),
        ]
        resolved_base = self.root_dir
        for cand in candidate_bases:
            if os.path.exists(cand) and os.path.isdir(cand):
                if any(target_split.lower() == d.lower() for d in os.listdir(cand) if os.path.isdir(os.path.join(cand, d))):
                    resolved_base = cand
                    break

        split_dir = None
        for d in os.listdir(resolved_base):
            if d.lower() == target_split.lower() and os.path.isdir(os.path.join(resolved_base, d)):
                split_dir = os.path.join(resolved_base, d)
                break
        if not split_dir or not os.path.exists(split_dir):
            return

        blur_dir = sharp_dir = None
        for sub in os.listdir(split_dir):
            sub_path = os.path.join(split_dir, sub)
            if os.path.isdir(sub_path):
                if sub.lower() in ["blur", "input", "degraded"]:
                    blur_dir = sub_path
                elif sub.lower() in ["sharp", "target", "clean", "gt"]:
                    sharp_dir = sub_path

        if blur_dir and sharp_dir:
            exts = ("*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG")
            blurs, sharps = [], []
            for ext in exts:
                blurs.extend(glob.glob(os.path.join(blur_dir, "**", ext), recursive=True))
                sharps.extend(glob.glob(os.path.join(sharp_dir, "**", ext), recursive=True))
            blurs, sharps = sorted(blurs), sorted(sharps)
            sharp_rel_map = {os.path.relpath(f, sharp_dir): f for f in sharps}
            sharp_base_map = {os.path.basename(f): f for f in sharps}
            matched_b, matched_s = [], []
            for b in blurs:
                rel = os.path.relpath(b, blur_dir)
                base = os.path.basename(b)
                if rel in sharp_rel_map:
                    matched_b.append(b); matched_s.append(sharp_rel_map[rel])
                elif base in sharp_base_map:
                    matched_b.append(b); matched_s.append(sharp_base_map[base])
            if matched_b:
                self.degraded_paths, self.clean_paths = matched_b, matched_s
                print(f"Successfully loaded GoPro [{split}]: {len(self.degraded_paths)} pairs matched.")
                return
            elif len(blurs) == len(sharps) and len(blurs) > 0:
                self.degraded_paths, self.clean_paths = blurs, sharps
                print(f"Successfully loaded GoPro [{split}]: {len(self.degraded_paths)} pairs (by index).")
                return

        all_blurs, all_sharps = [], []
        for root, dirs, files in os.walk(split_dir):
            if os.path.basename(root).lower() == "blur":
                all_blurs.extend([os.path.join(root, f) for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            elif os.path.basename(root).lower() == "sharp":
                all_sharps.extend([os.path.join(root, f) for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        if all_blurs and all_sharps:
            self.degraded_paths = sorted(all_blurs)
            self.clean_paths = sorted(all_sharps)
            min_len = min(len(self.degraded_paths), len(self.clean_paths))
            self.degraded_paths = self.degraded_paths[:min_len]
            self.clean_paths = self.clean_paths[:min_len]
            print(f"Successfully loaded GoPro [{split}] via nested sequences: {len(self.degraded_paths)} pairs.")

    def _map_generic_paths(self, subset: str = None):
        self.degraded_paths, self.clean_paths = [], []
        if not os.path.exists(self.root_dir):
            return
        target_split = subset if subset else self.split

        all_files = []
        for root, _, files in os.walk(self.root_dir):
            if target_split.lower() in root.lower().split(os.sep):
                for f in files:
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                        all_files.append(os.path.join(root, f))

        degraded_sigs = ['blur', 'input', 'degraded', 'noisy', 'rain', 'lq', 'corrupted', 'source']
        clean_sigs = ['sharp', 'target', 'clean', 'groundtruth', 'gt', 'hq', 'original', 'reference']

        degraded_candidates, clean_candidates = [], []
        for f in all_files:
            path_parts = f.lower().split(os.sep)
            if any(sig in path_parts for sig in degraded_sigs):
                degraded_candidates.append(f)
            elif any(sig in path_parts for sig in clean_sigs):
                clean_candidates.append(f)

        if not degraded_candidates or not clean_candidates:
            degraded_candidates = [f for f in all_files if any(sig in os.path.basename(f).lower() for sig in degraded_sigs)]
            clean_candidates = [f for f in all_files if any(sig in os.path.basename(f).lower() for sig in clean_sigs)]

        if degraded_candidates and clean_candidates:
            self.degraded_paths = sorted(degraded_candidates)
            self.clean_paths = sorted(clean_candidates)
            min_len = min(len(self.degraded_paths), len(self.clean_paths))
            self.degraded_paths = self.degraded_paths[:min_len]
            self.clean_paths = self.clean_paths[:min_len]
            print(f"Loaded {self.task} [{target_split}]: {len(self.degraded_paths)} pairs.")

    def _download_with_progress(self, mirrors: List[str], dest: str):
        class TqdmUpTo(tqdm):
            def update_to(self, b=1, bsize=1, tsize=None):
                if tsize is not None:
                    self.total = tsize
                self.update(b * bsize - self.n)

        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

        success = False
        for url in mirrors:
            print(f"Attempting download from mirror: {url}")
            try:
                if "drive.google.com" in url or len(url) == 33:
                    gdown.download(id=url, output=dest, quiet=False)
                    success = True
                    break
                else:
                    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
                    with urllib.request.urlopen(req, context=ctx, timeout=30) as response:
                        total_size = int(response.info().get("Content-Length", 0))
                        with TqdmUpTo(unit='B', unit_scale=True, unit_divisor=1024, miniters=1,
                                       desc=f"Downloading {self.task}", total=total_size) as t:
                            with open(dest, 'wb') as out_file:
                                while True:
                                    buffer = response.read(8192)
                                    if not buffer:
                                        break
                                    out_file.write(buffer)
                                    t.update(len(buffer))
                    success = True
                    break
            except Exception as e:
                print(f"Mirror failed ({url}): {e}")
                if os.path.exists(dest):
                    os.remove(dest)

        if not success:
            print(f"\nCRITICAL WARNING: All automated download mirrors failed for {self.task}. "
                  f"Please manually download and extract the dataset into {self.root_dir}.")

    def _ensure_data_exists(self):
        mirrors = self.DATASET_MIRRORS.get(self.task)
        if not mirrors:
            return
        archive_path = os.path.join(self.root_dir, f"{self.task}.archive")
        print(f"\nInitiating download sequence for {self.task} dataset...")
        self._download_with_progress(mirrors, archive_path)
        if os.path.exists(archive_path):
            print(f"Extracting {self.task}...")
            try:
                if archive_path.endswith('.zip') or zipfile.is_zipfile(archive_path):
                    with zipfile.ZipFile(archive_path, 'r') as zip_ref:
                        zip_ref.extractall(self.root_dir)
                elif archive_path.endswith('.tar') or archive_path.endswith('.tar.gz'):
                    with tarfile.open(archive_path, 'r:*') as tar_ref:
                        tar_ref.extractall(self.root_dir)
            except Exception as e:
                print(f"Extraction failed for {self.task}: {e}")
            finally:
                if os.path.exists(archive_path):
                    os.remove(archive_path)

    def __len__(self):
        return len(self.degraded_paths)

    def __getitem__(self, idx):
        degraded_img = Image.open(self.degraded_paths[idx]).convert('RGB')
        clean_img = Image.open(self.clean_paths[idx]).convert('RGB')
        return self._paired_transform(degraded_img, clean_img)


def split_train_val(dataset: Dataset, val_fraction: float, seed: int) -> Tuple[Subset, Subset]:
    """
    Carve a validation subset OUT OF TRAIN, deterministically, using a local
    RNG (never the global torch RNG). This replaces the original code's use
    of the official GoPro *test* split for validation/checkpoint-selection,
    which silently leaked test data into model selection (see chat notes).
    """
    n = len(dataset)
    if n == 0:
        return Subset(dataset, []), Subset(dataset, [])
    n_val = max(1, int(round(n * val_fraction)))
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    val_idx = sorted(idx[:n_val])
    train_idx = sorted(idx[n_val:])
    return Subset(dataset, train_idx), Subset(dataset, val_idx)


class _EmptyDataset(Dataset):
    """Trivial always-empty dataset, used as a safe fallback instead of the
    original code's `Subset(datasets[0], [])`, which crashed with an
    IndexError whenever `datasets` itself was empty (and `ConcatDataset([])`
    itself also refuses an empty list)."""

    def __len__(self):
        return 0

    def __getitem__(self, idx):
        raise IndexError("_EmptyDataset has no elements")


def create_balanced_merged_dataset(datasets: List[Dataset]) -> Dataset:
    valid_datasets = [d for d in datasets if len(d) > 0]
    if not valid_datasets:
        print("WARNING: No valid datasets loaded for merging. Returning an empty dataset.")
        return _EmptyDataset()

    min_len = min(len(d) for d in valid_datasets)
    balanced_subsets = []
    for d in valid_datasets:
        indices = torch.linspace(0, len(d) - 1, min_len).long().tolist()
        balanced_subsets.append(Subset(d, indices))
    return ConcatDataset(balanced_subsets)


# ==============================================================================
# 3. SHARED SIGNAL-PROCESSING PRIMITIVE
# ==============================================================================
def hilbert_analytic_signal(x: torch.Tensor) -> torch.Tensor:
    """
    Analytic signal of a real tensor along its LAST axis via one-sided FFT
    masking (discrete Hilbert transform). Factored out so both the
    Cohen-class Wiener unit and the new cross-branch coherence gate share one
    implementation instead of duplicating the math.

    Root-cause fix for the NaN crash under AMP: under `torch.autocast`, the
    conv/norm layers feeding this function run in fp16, so `x` can arrive as
    a float16 tensor. `torch.fft.fft` on a float16 REAL input happily returns
    a `ComplexHalf` (complex32) tensor -- PyTorch documents ComplexHalf as
    "experimental, many operators don't support it yet" (that is the exact
    warning seen at training time), and the complex arithmetic downstream
    (conjugate multiply, reflect-padding, fancy indexing, a second FFT along
    the lag axis) silently produces NaN/Inf through that unsupported dtype
    instead of raising. FFT-based spectral estimation is therefore forced to
    run in float32 with autocast explicitly disabled for this op, regardless
    of the ambient precision policy -- this is the fix PyTorch's own AMP docs
    prescribe for FFT subregions, not a mask/skip of the resulting NaNs.
    """
    device_type = "cuda" if x.is_cuda else "cpu"
    with torch.autocast(device_type=device_type, enabled=False):
        x = x.float()
        W = x.shape[-1]
        Xf = torch.fft.fft(x, dim=-1)
        h = torch.zeros_like(Xf)
        h[..., 0] = 1.0
        if W % 2 == 0:
            h[..., 1:W // 2] = 2.0
            h[..., W // 2] = 1.0
        else:
            h[..., 1:(W + 1) // 2] = 2.0
        return torch.fft.ifft(Xf * h, dim=-1)


# ==============================================================================
# 4. SINA-NET CORE BLOCKS (unchanged design, reused verbatim across levels)
# ==============================================================================
class CohenClassSpectralWienerUnit(nn.Module):
    def __init__(self, channels: int, lag: int = 2, smooth_sigma: float = 1.0, eps: float = 1e-6):
        super().__init__()
        self.lag = lag
        self.L = 2 * lag + 1
        self.smooth_sigma = smooth_sigma
        self.eps = eps

        hidden = max(int(channels * 0.5), 4)
        self.psd_estimator = nn.Sequential(
            nn.Conv2d(channels * 2 * self.L, hidden, kernel_size=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(hidden, channels * 2, kernel_size=1),
        )
        self.residual_scale = nn.Parameter(torch.zeros(1, channels, 1, 1))

    @staticmethod
    def _reflect_pad_complex(z: torch.Tensor, pad: int) -> torch.Tensor:
        z_re = F.pad(z.real, (pad, pad, 0, 0), mode="reflect")
        z_im = F.pad(z.imag, (pad, pad, 0, 0), mode="reflect")
        return torch.complex(z_re.contiguous(), z_im.contiguous())

    def _spwvd_last_axis(self, x: torch.Tensor) -> torch.Tensor:
        # The whole smoothed pseudo-Wigner-Ville estimate is complex-valued
        # (conjugate products, a second FFT along the lag axis). Same reason
        # as `hilbert_analytic_signal`: keep it out of autocast's fp16 path
        # end-to-end so no intermediate silently degrades to ComplexHalf.
        device_type = "cuda" if x.is_cuda else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            x = x.float()
            B, C, H, W = x.shape
            device = x.device
            z = hilbert_analytic_signal(x)
            z_pad = self._reflect_pad_complex(z, self.lag)

            arange_W = torch.arange(W, device=device)
            lags = torch.arange(-self.lag, self.lag + 1, device=device)

            pos_idx = arange_W.unsqueeze(1) + lags + self.lag
            neg_idx = arange_W.unsqueeze(1) - lags + self.lag

            pos = z_pad[..., pos_idx]
            neg = z_pad[..., neg_idx]
            R = pos * torch.conj(neg)

            g = torch.exp(-lags.float() ** 2 / (2.0 * self.smooth_sigma ** 2))
            g = g / g.sum()
            R = R * g.view(1, 1, 1, 1, self.L)

            tfd = torch.fft.fft(R, dim=-1)
            return tfd.real ** 2 + tfd.imag ** 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        psd_w = self._spwvd_last_axis(x)

        x_t = x.transpose(-1, -2).contiguous()
        psd_h = self._spwvd_last_axis(x_t).transpose(2, 3).contiguous()

        psd_w = psd_w.permute(0, 1, 4, 2, 3).contiguous().reshape(B, C * self.L, H, W)
        psd_h = psd_h.permute(0, 1, 4, 2, 3).contiguous().reshape(B, C * self.L, H, W)

        # The PSD tensors are squared FFT magnitudes of the analytic signal,
        # so for locally-coherent image content they can legitimately reach
        # O(1e4-1e5). Fed to the 1x1 estimator under autocast, those values
        # are downcast to fp16 (range ~6.5e4) and overflow to inf; the
        # subsequent softplus ratio s_signal / (s_signal + s_noise + eps)
        # then becomes inf/inf = NaN. Running the estimator itself in fp32
        # removes the overflow at its source. (No nan-masking afterwards.)
        device_type = "cuda" if x.is_cuda else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            psd_logits = self.psd_estimator(torch.cat([psd_w, psd_h], dim=1).float())
            s_signal, s_noise = torch.chunk(psd_logits, 2, dim=1)
            s_signal, s_noise = F.softplus(s_signal), F.softplus(s_noise)
            H_opt = torch.clamp(s_signal / (s_signal + s_noise + self.eps), 0.0, 1.0)

        self.H_opt = H_opt
        return x + (x * H_opt.to(x.dtype)) * self.residual_scale


class KLDivergenceGuidedDiNA(nn.Module):
    def __init__(self, dim: int, num_heads: int, kernel_size: int, dilation: int,
                 sigma: float = 0.5, temp_min: float = 0.2, temp_max: float = 3.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.kernel_size = kernel_size
        self.k_sq = kernel_size ** 2
        self.dilation = dilation
        self.sigma = sigma
        self.log_k_sq = math.log(self.k_sq)
        self.temp_min = temp_min
        self.temp_max = temp_max

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=False)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.rpb = nn.Parameter(torch.zeros(num_heads, kernel_size, kernel_size))
        nn.init.trunc_normal_(self.rpb, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        pad = (self.kernel_size // 2) * self.dilation

        q, k, v = torch.chunk(self.qkv(x), 3, dim=1)
        q = q.view(B, self.num_heads, self.head_dim, H, W).permute(0, 1, 3, 4, 2).reshape(B, self.num_heads, H * W, self.head_dim)

        k_unf = F.unfold(k, kernel_size=self.kernel_size, dilation=self.dilation, padding=pad)
        v_unf = F.unfold(v, kernel_size=self.kernel_size, dilation=self.dilation, padding=pad)

        k_neigh = k_unf.view(B, self.num_heads, self.head_dim, self.k_sq, H * W).permute(0, 1, 4, 3, 2).contiguous()
        v_neigh = v_unf.view(B, self.num_heads, self.head_dim, self.k_sq, H * W).permute(0, 1, 4, 3, 2).contiguous()

        # Run the attention score, KL-temperature, both softmaxes, and the
        # value aggregation in fp32 regardless of the ambient autocast policy.
        # Under fp16 the QK^T contraction (and, after the KL-guided
        # temperature as low as 0.2, a further up-to-5x amplification before
        # the second softmax) can exceed fp16's ~6.55e4 dynamic range and
        # overflow to +inf, which softmax's exp/divide turns into NaN. This
        # is the actual NaN source in the attention branch -- not a spurious
        # input value -- and it is fixed by giving this op fp32's dynamic
        # range, not by masking the resulting NaN.
        device_type = "cuda" if x.is_cuda else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            q32 = q.float()
            k_neigh32 = k_neigh.float()
            v_neigh32 = v_neigh.float()

            attn_logits = torch.einsum("bhnd,bhnmd->bhnm", q32, k_neigh32) / math.sqrt(self.head_dim)
            attn_logits = attn_logits + self.rpb.float().view(self.num_heads, 1, self.k_sq)

            p_cond = F.softmax(attn_logits, dim=-1)
            kl = (p_cond * (torch.log(p_cond.clamp_min(1e-8)) + self.log_k_sq)).sum(dim=-1, keepdim=True).clamp_min(0.0)

            temperature = (1.0 * torch.pow(0.5, (kl / self.log_k_sq).clamp(0, 1) / self.sigma)).clamp(self.temp_min, self.temp_max)
            self.attn_guided = F.softmax(attn_logits / temperature, dim=-1)

            out = torch.einsum("bhnm,bhnmd->bhnd", self.attn_guided, v_neigh32)

        out = out.to(x.dtype)
        out = out.view(B, self.num_heads, H, W, self.head_dim).permute(0, 1, 4, 2, 3).reshape(B, C, H, W)
        return self.proj(out)


class DualGatedFeedForward(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        hidden = int(dim * 2.66)
        self.conv_in = nn.Conv2d(dim, hidden * 2, kernel_size=1, bias=False)
        self.depthwise = nn.Conv2d(hidden * 2, hidden * 2, kernel_size=3, padding=1, groups=hidden * 2, bias=False)
        self.conv_out = nn.Conv2d(hidden, dim, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, value = torch.chunk(self.depthwise(self.conv_in(x)), 2, dim=1)
        return self.conv_out(F.gelu(gate) * value)


class SINABlock(nn.Module):
    """The original 'global' block: Wiener spectral gate + KL-guided neighborhood
    attention + gated FFN. Unchanged from the flat model; now only ever applied
    at levels 1..3 (i.e. after >=1 downsample) so its O(H*W*k_sq) attention and
    O(H*W*L) spectral cost are paid at 1/4, 1/16 and 1/64 the original pixel
    count instead of always at full resolution."""

    def __init__(self, dim: int, num_heads: int, kernel_size: int, dilation: int, temp_min: float = 0.2):
        super().__init__()
        self.norm1 = nn.GroupNorm(1, dim)
        self.wiener = CohenClassSpectralWienerUnit(dim)
        self.attn = KLDivergenceGuidedDiNA(dim, num_heads, kernel_size, dilation, temp_min=temp_min)
        self.norm2 = nn.GroupNorm(1, dim)
        self.ffn = DualGatedFeedForward(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.wiener(self.norm1(x)))
        x = x + self.ffn(self.norm2(x))
        return x


class LocalBlock(nn.Module):
    """Cheap full-resolution block for level 0 (and refinement): depthwise 3x3
    spatial mixing + a SimpleGate-style pointwise gate, followed by the same
    DualGatedFeedForward used elsewhere. No attention, no spectral estimation
    -- this is where the U-Net gets its speed back relative to running SINABlock
    at 256x256 everywhere, while still doing real local work on fine detail
    (edges/texture) that the coarser, attention-heavy levels are bad at."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(1, dim)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)
        self.pw_gate = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=False)
        self.pw_out = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.norm2 = nn.GroupNorm(1, dim)
        self.ffn = DualGatedFeedForward(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dwconv(self.norm1(x))
        gate, value = torch.chunk(self.pw_gate(y), 2, dim=1)
        x = x + self.pw_out(F.gelu(gate) * value)
        x = x + self.ffn(self.norm2(x))
        return x


# ==============================================================================
# 5. NOVEL COMPONENT: SPECTRAL-COHERENCE-GATED SKIP FUSION
# ==============================================================================
class SpectralCoherenceGatedFusion(nn.Module):
    """
    Novel skip-connection fusion for the SINA-UNet decoder.

    A standard U-Net adds or concatenates the encoder skip into the decoder
    unconditionally. Here we instead estimate the local magnitude-squared
    *spectral coherence* between the encoder and decoder branches -- how well
    their instantaneous analytic-signal spectra agree, along both image axes,
    after local (learnable, Gaussian-initialized) smoothing -- and use it as a
    per-pixel, per-channel gate on the encoder contribution:

        fused = decoder_feat + sigmoid(gain * (coherence - 0.5) + bias) * proj(encoder_feat)

    Encoder-side structure that is spectrally inconsistent with what the
    decoder branch has already reconstructed (residual blur/rain/noise energy
    still sitting in the skip path) is damped; structure that is coherent
    (genuine edges/texture the decoder hasn't recovered yet) passes through at
    high gain. This reuses the exact analytic-signal construction the Wiener
    unit already relies on (`hilbert_analytic_signal`), but applies it
    *across* the encoder/decoder branches rather than within a single signal,
    which is the new idea: a signal-processing-grounded, content-adaptive
    alternative to both plain-add skips and generic learned-conv gates.
    """

    def __init__(self, channels: int, smooth_kernel: int = 5, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.proj_enc = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        pad = smooth_kernel // 2
        self.smooth = nn.Conv2d(channels, channels, kernel_size=smooth_kernel, padding=pad,
                                 groups=channels, bias=False)
        with torch.no_grad():
            ax = torch.arange(smooth_kernel).float() - smooth_kernel // 2
            g1d = torch.exp(-ax ** 2 / (2 * (smooth_kernel / 3.0) ** 2))
            g2d = torch.outer(g1d, g1d)
            g2d = g2d / g2d.sum()
            self.smooth.weight.copy_(g2d.expand(channels, 1, smooth_kernel, smooth_kernel).clone())

        self.gate_gain = nn.Parameter(torch.ones(1, channels, 1, 1) * 4.0)
        self.gate_bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.last_gate = None  # populated on forward for interpretability hooks

    def _smooth_complex(self, z: torch.Tensor) -> torch.Tensor:
        # `self.smooth` is an nn.Conv2d: called under ambient autocast on a
        # float32 input it would be silently cast to fp16 and handed back to
        # `torch.complex(...)`, reconstructing the exact ComplexHalf failure
        # mode described in `hilbert_analytic_signal`. This method is only
        # ever invoked from inside the `enabled=False` region set up in
        # `_axis_coherence`, so the conv genuinely runs in float32 here.
        return torch.complex(self.smooth(z.real), self.smooth(z.imag))

    def _axis_coherence(self, e: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        device_type = "cuda" if e.is_cuda else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            e, d = e.float(), d.float()
            ze = hilbert_analytic_signal(e)
            zd = hilbert_analytic_signal(d)
            cross = self._smooth_complex(ze * torch.conj(zd))
            pe = self.smooth(ze.real ** 2 + ze.imag ** 2)
            pd = self.smooth(zd.real ** 2 + zd.imag ** 2)
            return (cross.real ** 2 + cross.imag ** 2) / (pe * pd + self.eps)

    def _coherence(self, e: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        coh_w = self._axis_coherence(e, d)
        coh_h = self._axis_coherence(e.transpose(-1, -2), d.transpose(-1, -2)).transpose(-1, -2)
        return (0.5 * (coh_w + coh_h)).clamp(0.0, 1.0)

    def forward(self, decoder_feat: torch.Tensor, encoder_feat: torch.Tensor) -> torch.Tensor:
        coherence = self._coherence(encoder_feat, decoder_feat)  # float32, computed with autocast disabled
        # Keep the gate itself in fp32: coherence is a [0,1] quantity and the
        # sigmoid that turns it into a gate must not be evaluated in fp16,
        # where the affine argument could saturate/lose resolution and then
        # feed a badly-scaled gate into the encoder-skip product. No NaN can
        # enter here once the whole gate path shares the coherence's dtype.
        device_type = "cuda" if decoder_feat.is_cuda else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            gate = torch.sigmoid(self.gate_gain.float() * (coherence - 0.5) + self.gate_bias.float())
            proj_enc = self.proj_enc(encoder_feat.float())
            fused = decoder_feat.float() + gate * proj_enc
        self.last_gate = gate.detach()
        return fused.to(decoder_feat.dtype)


# ==============================================================================
# 6. UP/DOWN SAMPLING (standard Restormer/NAFNet-style, PixelShuffle-based)
# ==============================================================================
class Downsample(nn.Module):
    def __init__(self, n_feat: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, padding=1, bias=False),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat * 2, kernel_size=3, padding=1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


# ==============================================================================
# 7. SINA-NET (v2): 4-LEVEL U-NET WRAPPING THE SAME CORE BLOCKS
# ==============================================================================
class SINANet(nn.Module):
    """
    Hierarchical re-architecture of SINA-Net. Same head/tail global-residual
    design as the original; the body is now a 4-level encoder/bottleneck/
    decoder (matching the shape of Restormer/DiNAT-IR, the exact baselines the
    original file already benchmarks against) built entirely out of the
    original SINABlock (Wiener + KL-guided DiNA + FFN), a cheap LocalBlock for
    full-resolution levels, and the new SpectralCoherenceGatedFusion skip.
    """

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        dims = list(config.dims)
        assert len(dims) == 4

        self.head = nn.Conv2d(config.in_channels, dims[0], 3, 1, 1)

        def make_level_blocks(level_idx: int, dim: int, n_blocks: int) -> nn.Module:
            if level_idx < config.global_block_min_level:
                return nn.Sequential(*[LocalBlock(dim) for _ in range(n_blocks)])
            # temp_min grows with depth: shallower global levels are allowed to
            # sharpen further (more local focus), the bottleneck is kept softer
            # (more global mixing) -- a small extension of the original
            # KL-guided temperature idea across network depth.
            temp_min = 0.15 + 0.05 * level_idx
            dilations = [config.dilation_cycle[i % len(config.dilation_cycle)] for i in range(n_blocks)]
            return nn.Sequential(*[
                SINABlock(dim, config.num_heads, config.attn_kernel_size, dilations[i], temp_min=temp_min)
                for i in range(n_blocks)
            ])

        # Encoder
        self.enc0 = make_level_blocks(0, dims[0], config.enc_blocks[0])
        self.down0 = Downsample(dims[0])
        self.enc1 = make_level_blocks(1, dims[1], config.enc_blocks[1])
        self.down1 = Downsample(dims[1])
        self.enc2 = make_level_blocks(2, dims[2], config.enc_blocks[2])
        self.down2 = Downsample(dims[2])

        # Bottleneck
        self.bottleneck = make_level_blocks(3, dims[3], config.bottleneck_blocks)

        # Decoder
        self.up2 = Upsample(dims[3])
        self.fuse2 = SpectralCoherenceGatedFusion(dims[2])
        self.dec2 = make_level_blocks(2, dims[2], config.dec_blocks[0])

        self.up1 = Upsample(dims[2])
        self.fuse1 = SpectralCoherenceGatedFusion(dims[1])
        self.dec1 = make_level_blocks(1, dims[1], config.dec_blocks[1])

        self.up0 = Upsample(dims[1])
        self.fuse0 = SpectralCoherenceGatedFusion(dims[0])
        self.dec0 = make_level_blocks(0, dims[0], config.dec_blocks[2])

        self.refinement = nn.Sequential(*[LocalBlock(dims[0]) for _ in range(config.refinement_blocks)])
        self.tail = nn.Conv2d(dims[0], config.out_channels, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e0 = self.enc0(self.head(x))
        e1 = self.enc1(self.down0(e0))
        e2 = self.enc2(self.down1(e1))
        b = self.bottleneck(self.down2(e2))

        d2 = self.dec2(self.fuse2(self.up2(b), e2))
        d1 = self.dec1(self.fuse1(self.up1(d2), e1))
        d0 = self.dec0(self.fuse0(self.up0(d1), e0))

        out = self.refinement(d0)
        return self.tail(out) + x


# ==============================================================================
# 8. COMPOSITE LOSS FUNCTION (Utilizing pyiqa)
# ==============================================================================
class RestorationLoss(nn.Module):
    """
    Composite L1 + SSIM + LPIPS loss.

    NaN-source fix on the loss side:

    The model's output is `tail(features) + x` -- an unbounded residual added
    to the degraded image -- so `pred` is not guaranteed to lie in [0, 1],
    which is precisely the value range that pyiqa's `ssim`, `lpips` and `psnr`
    metrics are mathematically defined on (LPIPS in particular runs a
    pretrained feature network whose internal activations blow up on
    out-of-range inputs). Compounding that, the original code evaluated these
    metrics *under the ambient autocast context*, so that pretrained network
    ran in fp16 and its activations overflowed to inf; the metric then
    returns NaN. The fix here is to (a) run the pyiqa metric forwards in
    fp32 with autocast disabled, and (b) feed them `pred`/`target` clamped to
    the [0,1] domain the metrics are defined on. The L1 term is left on the
    raw (unclamped) prediction, since L1 is well-defined on unbounded inputs
    and clamping it would zero out the gradient for any out-of-range pixel.
    No nan_to_num / nanmean / isfinite masking anywhere.
    """

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.l1 = nn.L1Loss()
        self.lpips_metric = pyiqa.create_metric('lpips', device=config.device, as_loss=True)
        self.ssim_metric = pyiqa.create_metric('ssim', device=config.device, as_loss=True)
        self.psnr_metric = pyiqa.create_metric('psnr', device=config.device)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        # L1 is well-defined on unbounded inputs; keep it out of the clamped
        # block so out-of-range pixels still receive a gradient signal.
        loss_l1 = self.l1(pred, target)

        device_type = "cuda" if pred.is_cuda else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            # pyiqa metrics are defined on [0, 1]; clamp to that domain and
            # evaluate the metric networks in fp32 (see class docstring).
            pred_m = pred.float().clamp(0.0, 1.0)
            target_m = target.float().clamp(0.0, 1.0)

            loss_ssim = 1.0 - self.ssim_metric(pred_m, target_m).mean()
            loss_perceptual = self.lpips_metric(pred_m, target_m).mean()

            with torch.no_grad():
                psnr_val = self.psnr_metric(pred_m, target_m).mean().item()

        total_loss = (self.config.lambda_l1 * loss_l1) + \
                     (self.config.lambda_ssim * loss_ssim) + \
                     (self.config.lambda_lpips * loss_perceptual)

        with torch.no_grad():
            metrics = {
                "loss_l1": loss_l1.item(),
                "psnr": psnr_val,
                "ssim": 1.0 - loss_ssim.item(),
            }
        return total_loss, metrics


# ==============================================================================
# 9. MODEL TRAINER
# ==============================================================================
class ModelTrainer:
    def __init__(self, config: Config, model: nn.Module, train_loader: DataLoader,
                 val_loader: DataLoader, criterion: nn.Module):
        self.config = config
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.lr, weight_decay=1e-4)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=config.epochs)
        self.amp_device_type = "cuda" if config.device.startswith("cuda") else "cpu"
        # torch.cuda.amp.GradScaler(...) is deprecated in favor of the
        # device-generic torch.amp.GradScaler('cuda', ...).
        self.scaler = torch.amp.GradScaler(self.amp_device_type,
                                            enabled=config.use_amp and config.device.startswith("cuda"))

        self.start_epoch = 0
        self.best_psnr = 0.0

        try:
            os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        except OSError:
            pass

        if self.config.resume_training:
            self._resume_checkpoint()

    def _resume_checkpoint(self):
        chkpt_path = os.path.join(self.config.checkpoint_dir, "latest.pth")
        if os.path.exists(chkpt_path):
            chkpt = torch.load(chkpt_path, map_location=self.config.device)
            self.model.load_state_dict(chkpt['model'])
            self.optimizer.load_state_dict(chkpt['optimizer'])
            self.scheduler.load_state_dict(chkpt['scheduler'])
            self.start_epoch = chkpt['epoch'] + 1
            self.best_psnr = chkpt['best_psnr']
            print(f"Resumed from epoch {self.start_epoch} | Best PSNR: {self.best_psnr:.2f}")

    def _save_checkpoint(self, epoch: int, psnr: float, is_best: bool = False):
        try:
            state = {
                'epoch': epoch,
                'model': self.model.state_dict(),
                'optimizer': self.optimizer.state_dict(),
                'scheduler': self.scheduler.state_dict(),
                'best_psnr': self.best_psnr,
            }
            torch.save(state, os.path.join(self.config.checkpoint_dir, "latest.pth"))
            if is_best:
                torch.save(state, os.path.join(self.config.checkpoint_dir, "best.pth"))
        except OSError:
            print("Warning: Could not save checkpoint (Read-Only filesystem).")

    def train(self):
        if len(self.train_loader.dataset) == 0:
            print("\nNo valid training data found. Skipping training phase.")
            return

        use_amp = self.config.use_amp and self.config.device.startswith("cuda")

        for epoch in range(self.start_epoch, self.config.epochs):
            self.model.train()
            pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.config.epochs} [Train]")
            for degraded, clean in pbar:
                degraded, clean = degraded.to(self.config.device), clean.to(self.config.device)

                self.optimizer.zero_grad(set_to_none=True)
                # torch.cuda.amp.autocast(...) is deprecated in favor of the
                # device-generic torch.amp.autocast('cuda', ...).
                with torch.amp.autocast(self.amp_device_type, enabled=use_amp):
                    pred = self.model(degraded)
                    loss, metrics = self.criterion(pred, clean)

                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()

                pbar.set_postfix({"Loss": f"{loss.item():.4f}", "PSNR": f"{metrics['psnr']:.2f}"})

            self.scheduler.step()
            val_psnr = self._validate(epoch)

            is_best = val_psnr > self.best_psnr
            if is_best:
                self.best_psnr = val_psnr
            self._save_checkpoint(epoch, val_psnr, is_best)

    @torch.no_grad()
    def _validate(self, epoch: int) -> float:
        self.model.eval()
        if len(self.val_loader.dataset) == 0:
            return 0.0

        total_psnr = 0.0
        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch+1}/{self.config.epochs} [Val]")
        for degraded, clean in pbar:
            degraded, clean = degraded.to(self.config.device), clean.to(self.config.device)
            pred = self.model(degraded)
            _, metrics = self.criterion(pred, clean)
            total_psnr += metrics['psnr']
            pbar.set_postfix({"PSNR": f"{metrics['psnr']:.2f}"})

        avg_psnr = total_psnr / len(self.val_loader)
        print(f"Validation PSNR: {avg_psnr:.2f} dB")
        return avg_psnr


# ==============================================================================
# 10. EXPLAINABLE INFERENCER
# ==============================================================================
class ModelInferencer:
    """
    Same interpretability outputs as the original file (LR/Restored/GT panels,
    error maps, per-head attention maps, Wiener gain maps), plus the new
    coherence-gate maps from SpectralCoherenceGatedFusion. Bug fix: the
    forward hooks now only pull tensors to CPU when a visualization is
    actually about to be produced for the current sample -- the original code
    did a `.detach().cpu()` sync for every Wiener unit and every attention
    module on EVERY forward pass during inference, adding several GPU-CPU
    syncs per image regardless of whether `save_interpretability_maps` was
    even used for that sample.
    """

    def __init__(self, config: Config, model: nn.Module):
        self.config = config
        self.model = model
        self.output_dir = config.output_dir
        try:
            os.makedirs(self.output_dir, exist_ok=True)
        except OSError:
            pass

        self.psnr_metric = pyiqa.create_metric('psnr', device=config.device)
        self.ssim_metric = pyiqa.create_metric('ssim', device=config.device)

        self.capture_enabled = False
        self.wiener_masks = []
        self.attn_maps = []
        self.coherence_maps = []
        self._register_hooks()

    def _register_hooks(self):
        def wiener_hook(module, inp, out):
            if self.capture_enabled:
                self.wiener_masks.append(module.H_opt.detach().cpu())

        def attn_hook(module, inp, out):
            if self.capture_enabled:
                self.attn_maps.append(module.attn_guided.detach().cpu())

        def fusion_hook(module, inp, out):
            if self.capture_enabled and module.last_gate is not None:
                self.coherence_maps.append(module.last_gate.cpu())

        for module in self.model.modules():
            if isinstance(module, CohenClassSpectralWienerUnit):
                module.register_forward_hook(wiener_hook)
            elif isinstance(module, KLDivergenceGuidedDiNA):
                module.register_forward_hook(attn_hook)
            elif isinstance(module, SpectralCoherenceGatedFusion):
                module.register_forward_hook(fusion_hook)

    @staticmethod
    def _to_hwc(t: torch.Tensor) -> np.ndarray:
        return t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()

    def _save_lr_restored_gt(self, degraded, restored, clean, path, psnr=None, ssim=None):
        lr_np = self._to_hwc(degraded)
        rs_np = self._to_hwc(restored)
        gt_np = self._to_hwc(clean)

        err_lr = np.abs(lr_np - gt_np).mean(axis=-1)
        err_rs = np.abs(rs_np - gt_np).mean(axis=-1)

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        axes[0, 0].imshow(lr_np); axes[0, 0].set_title("Degraded (LR)")
        title_rs = "Restored (SINA-Net)"
        if psnr is not None and ssim is not None:
            title_rs += f"\nPSNR {psnr:.2f} dB | SSIM {ssim:.4f}"
        axes[0, 1].imshow(rs_np); axes[0, 1].set_title(title_rs)
        axes[0, 2].imshow(gt_np); axes[0, 2].set_title("Ground Truth")

        im1 = axes[1, 0].imshow(err_lr, cmap='inferno', vmin=0, vmax=0.5)
        axes[1, 0].set_title(f"|LR - GT| (mean err {err_lr.mean():.4f})")
        plt.colorbar(im1, ax=axes[1, 0], fraction=0.046)

        im2 = axes[1, 1].imshow(err_rs, cmap='inferno', vmin=0, vmax=0.5)
        axes[1, 1].set_title(f"|Restored - GT| (mean err {err_rs.mean():.4f})")
        plt.colorbar(im2, ax=axes[1, 1], fraction=0.046)

        axes[1, 2].hist(err_lr.flatten(), bins=60, alpha=0.6, label='LR', color='tab:red')
        axes[1, 2].hist(err_rs.flatten(), bins=60, alpha=0.6, label='Restored', color='tab:green')
        axes[1, 2].set_yscale('log')
        axes[1, 2].set_title("Error Distribution")
        axes[1, 2].set_xlabel("|error|")
        axes[1, 2].legend()

        for ax in axes.flat:
            if ax.images:
                ax.set_xticks([]); ax.set_yticks([])
            elif ax.get_xlabel() == "":
                ax.axis('off')

        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close(fig)

    def _save_attention_visualization(self, attn_maps, path, layer_idx):
        if not attn_maps:
            return
        attn = attn_maps[layer_idx]
        B, num_heads, N, k_sq = attn.shape
        H = W = int(round(math.sqrt(N)))
        if H * W != N:
            return
        center_idx = k_sq // 2

        attn_avg = attn[0].mean(dim=-1).view(num_heads, H, W).numpy()
        attn_center = attn[0, :, :, center_idx].view(num_heads, H, W).numpy()

        cols = min(num_heads, 4)
        rows_per_type = math.ceil(num_heads / cols)
        fig, axes = plt.subplots(2 * rows_per_type, cols, figsize=(3.2 * cols, 6 * rows_per_type))
        axes = np.atleast_2d(axes)

        for h in range(num_heads):
            r, c = divmod(h, cols)
            ax = axes[r, c]
            im = ax.imshow(attn_avg[h], cmap='viridis')
            ax.set_title(f"Layer {layer_idx} | Head {h}\nMean attn", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
            plt.colorbar(im, ax=ax, fraction=0.046)

        for h in range(num_heads):
            r, c = divmod(h, cols)
            ax = axes[rows_per_type + r, c]
            im = ax.imshow(attn_center[h], cmap='magma')
            ax.set_title(f"Layer {layer_idx} | Head {h}\nCenter attn", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
            plt.colorbar(im, ax=ax, fraction=0.046)

        for i in range(num_heads, rows_per_type * cols):
            axes[i // cols, i % cols].axis('off')
            axes[rows_per_type + i // cols, i % cols].axis('off')

        plt.suptitle(f"Neighborhood Attention Visualization - Layer {layer_idx}", fontsize=12)
        plt.tight_layout()
        plt.savefig(path, dpi=130, bbox_inches='tight')
        plt.close(fig)

    def _save_wiener_visualization(self, wiener_masks, path, layer_idx):
        if not wiener_masks:
            return
        mask = wiener_masks[layer_idx]
        if mask.dim() != 4:
            return
        m = mask[0]
        C = m.shape[0]
        m_avg = m.mean(dim=0).numpy()

        n_show = min(C, 3)
        cols = n_show + 2
        fig, axes = plt.subplots(1, cols, figsize=(3.2 * cols, 3.6))

        for i in range(n_show):
            im = axes[i].imshow(m[i].numpy(), cmap='hot', vmin=0, vmax=1)
            axes[i].set_title(f"Ch {i}", fontsize=9)
            axes[i].set_xticks([]); axes[i].set_yticks([])
            plt.colorbar(im, ax=axes[i], fraction=0.046)

        im = axes[n_show].imshow(m_avg, cmap='hot', vmin=0, vmax=1)
        axes[n_show].set_title("Mean over channels", fontsize=9)
        axes[n_show].set_xticks([]); axes[n_show].set_yticks([])
        plt.colorbar(im, ax=axes[n_show], fraction=0.046)

        axes[n_show + 1].hist(m_avg.flatten(), bins=50, range=(0, 1), color='steelblue', alpha=0.8)
        axes[n_show + 1].set_title("Gain distribution", fontsize=9)
        axes[n_show + 1].set_xlabel("gain")

        plt.suptitle(f"Wiener Spectral Gain (H_opt) - Layer {layer_idx}", fontsize=12)
        plt.tight_layout()
        plt.savefig(path, dpi=130, bbox_inches='tight')
        plt.close(fig)

    def _save_coherence_visualization(self, coherence_maps, path, level_idx):
        if not coherence_maps:
            return
        gate = coherence_maps[level_idx][0]  # (C, H, W)
        gate_avg = gate.mean(dim=0).numpy()

        fig, axes = plt.subplots(1, 2, figsize=(7, 3.4))
        im = axes[0].imshow(gate_avg, cmap='plasma', vmin=0, vmax=1)
        axes[0].set_title(f"Skip gate (mean over ch.) - level {level_idx}", fontsize=9)
        axes[0].set_xticks([]); axes[0].set_yticks([])
        plt.colorbar(im, ax=axes[0], fraction=0.046)

        axes[1].hist(gate_avg.flatten(), bins=50, range=(0, 1), color='tab:purple', alpha=0.8)
        axes[1].set_title("Gate distribution", fontsize=9)
        axes[1].set_xlabel("gate value")

        plt.suptitle(f"Spectral Coherence Skip Gate - level {level_idx}", fontsize=12)
        plt.tight_layout()
        plt.savefig(path, dpi=130, bbox_inches='tight')
        plt.close(fig)

    @torch.no_grad()
    def inference(self, loader: DataLoader, dataset_name: str) -> dict:
        if len(loader.dataset) == 0:
            print(f"WARNING: Cannot perform inference on {dataset_name}. The dataset is empty. Returning 0.0 metrics.")
            return {"psnr": 0.0, "ssim": 0.0}

        self.model.eval()
        total_psnr, total_ssim = 0.0, 0.0

        ds_dir = os.path.join(self.output_dir, dataset_name)
        try:
            os.makedirs(ds_dir, exist_ok=True)
        except OSError:
            ds_dir = self.output_dir

        num_visual = max(0, int(self.config.num_visualization_samples))

        for idx, (degraded, clean) in enumerate(tqdm(loader, desc=f"Inferencing {dataset_name}")):
            want_visual = self.config.save_interpretability_maps and idx < num_visual
            self.capture_enabled = want_visual
            self.wiener_masks.clear()
            self.attn_maps.clear()
            self.coherence_maps.clear()

            degraded, clean = degraded.to(self.config.device), clean.to(self.config.device)
            pred = self.model(degraded).clamp(0, 1)
            psnr = self.psnr_metric(pred, clean).mean().item()
            ssim = self.ssim_metric(pred, clean).mean().item()

            total_psnr += psnr
            total_ssim += ssim

            if want_visual:
                try:
                    d_img = degraded[0].detach().cpu()
                    p_img = pred[0].detach().cpu()
                    g_img = clean[0].detach().cpu()

                    self._save_lr_restored_gt(
                        d_img, p_img, g_img,
                        os.path.join(ds_dir, f"sample_{idx:03d}_comparison.png"),
                        psnr=psnr, ssim=ssim,
                    )
                    for layer_idx in range(len(self.attn_maps)):
                        self._save_attention_visualization(
                            self.attn_maps, os.path.join(ds_dir, f"sample_{idx:03d}_attention_layer{layer_idx}.png"), layer_idx)
                    for layer_idx in range(len(self.wiener_masks)):
                        self._save_wiener_visualization(
                            self.wiener_masks, os.path.join(ds_dir, f"sample_{idx:03d}_wiener_layer{layer_idx}.png"), layer_idx)
                    for level_idx in range(len(self.coherence_maps)):
                        self._save_coherence_visualization(
                            self.coherence_maps, os.path.join(ds_dir, f"sample_{idx:03d}_coherence_level{level_idx}.png"), level_idx)

                    if idx == 0:
                        torch.save(self.wiener_masks, os.path.join(ds_dir, "wiener_gains.pt"))
                        torch.save(self.attn_maps, os.path.join(ds_dir, "attn_maps.pt"))
                        torch.save(self.coherence_maps, os.path.join(ds_dir, "coherence_gates.pt"))
                        torchvision.utils.save_image(pred, os.path.join(ds_dir, "restored_sample000.png"))
                        torchvision.utils.save_image(degraded, os.path.join(ds_dir, "degraded_sample000.png"))
                        torchvision.utils.save_image(clean, os.path.join(ds_dir, "gt_sample000.png"))
                except OSError:
                    pass

        self.capture_enabled = False
        return {"psnr": total_psnr / len(loader), "ssim": total_ssim / len(loader)}


# ==============================================================================
# 11. BENCHMARKING & EXECUTION
# ==============================================================================
def benchmark_model(model: nn.Module, device: str, input_size: tuple = (1, 3, 256, 256)):
    """Profiles Parameters, GFLOPs, and pure inference speed.

    Caveat (kept from the original file, now stated explicitly): `thop.profile`
    only has built-in hooks for standard layers (Conv/Linear/BN/...). It does
    NOT count `torch.fft.fft/ifft`, `F.unfold`, or `torch.einsum`, all of which
    this architecture uses heavily in CohenClassSpectralWienerUnit and
    KLDivergenceGuidedDiNA. The GFLOPs number below is therefore a LOWER BOUND
    on true compute, not the real cost -- measured wall-clock latency is the
    trustworthy number here, and it is what should be reported/compared
    against baselines, not the thop GFLOPs figure alone.
    """
    model.eval()
    dummy_input = torch.randn(*input_size).to(device)

    macs, params = profile(model, inputs=(dummy_input,), verbose=False)

    print("\nWarming up GPU for inference profiling...")
    with torch.no_grad():
        for _ in range(10):
            model(dummy_input)

        if device.startswith("cuda"):
            torch.cuda.synchronize()
        start_time = time.time()
        iterations = 100
        for _ in range(iterations):
            model(dummy_input)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        end_time = time.time()

    ms_per_image = ((end_time - start_time) * 1000) / iterations

    print("\n" + "=" * 50)
    print("MODEL BENCHMARK METRICS")
    print("=" * 50)
    print(f"Total Parameters:  {params / 1e6:.2f} M")
    print(f"GFLOPs (MACs, thop lower bound -- excludes FFT/unfold/einsum): {macs / 1e9:.2f} G")
    print(f"Inference Speed:   {ms_per_image:.2f} ms/image ({input_size[-2]}x{input_size[-1]})")
    print("=" * 50 + "\n")

    return params / 1e6, macs / 1e9


def print_paper_tables(results: dict, params: float, gflops: float):
    print("\n" + "=" * 80)
    print("Table 1: Comparisons of image restoration models on GoPro and HIDE datasets.")
    print("=" * 80)
    print("""
| Method          | GoPro PSNR ↑ | GoPro SSIM ↑ | HIDE PSNR ↑ | HIDE SSIM ↑ | Params (M) ↓ | FLOPs (G) ↓ |
| :-------------- | :----------: | :----------: | :---------: | :---------: | :----------: | :---------: |
| Restormer 2022  | 32.92        | 0.961        | 31.22       | 0.942       | 26.13        | 35.31       |
| DiNAT-IR 2025   | 33.80        | 0.967        | 31.57       | 0.945       | 25.90        | 45.62       |
| **SINA-Net**    | **{:.2f}**   | **{:.3f}**   | **{:.2f}**  | **{:.3f}**  | **{:.2f}**   | **{:.2f}**  |
""".format(results['GoPro']['psnr'], results['GoPro']['ssim'],
           results['HIDE']['psnr'], results['HIDE']['ssim'], params, gflops))

    print("\n" + "=" * 80)
    print("Table 2: Dual-Pixel Defocus Deblurring comparisons on the DPDD dataset.")
    print("=" * 80)
    print("""
| Method          | Combined PSNR ↑| Combined SSIM ↑|
| :-------------- | :------------: | :------------: |
| GRL-BD 2023     | 27.04          | 0.825          |
| DiNAT-IRD       | 27.05          | 0.826          |
| **SINA-Net**    | **{:.2f}**     | **{:.3f}**     |
""".format(results['DPDD']['psnr'], results['DPDD']['ssim']))

    print("\n" + "=" * 80)
    print("Table 3: Image deraining results.")
    print("=" * 80)
    print("""
| Method          | Rain100H PSNR | Rain100L PSNR | Test2800 PSNR | Test1200 PSNR | Test100 PSNR |
| :-------------- | :-----------: | :-----------: | :-----------: | :-----------: | :----------: |
| Restormer 2022  | 31.46         | 38.99         | 34.18         | 33.19         | 32.00        |
| DiNAT-IR 2025   | 31.26         | 38.93         | 33.91         | 32.31         | 31.22        |
| **SINA-Net**    | **{:.2f}**    | **{:.2f}**    | **{:.2f}**    | **{:.2f}**    | **{:.2f}**   |
""".format(results['Rain100H']['psnr'], results['Rain100L']['psnr'],
           results['Test2800']['psnr'], results['Test1200']['psnr'], results['Test100']['psnr']))

    print("\n" + "=" * 80)
    print("Table 4: Real image denoising results on SIDD dataset.")
    print("=" * 80)
    print("""
| Method          | PSNR ↑     | SSIM ↑     |
| :-------------- | :--------: | :--------: |
| Restormer 2022  | 40.02      | 0.960      |
| DiNAT-IR 2025   | 39.89      | 0.960      |
| **SINA-Net**    | **{:.2f}** | **{:.3f}** |
""".format(results['SIDD']['psnr'], results['SIDD']['ssim']))
    print("=" * 80 + "\n")


def main():
    config = Config()
    torch.manual_seed(config.seed)
    random.seed(config.seed)
    np.random.seed(config.seed)
    if config.device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True

    print("Initializing Multi-Task Restoration Datasets & Checking Paths...")

    ds_gopro_train = ImageRestorationDataset(config.path_gopro, "GoPro", "train", patch_size=config.patch_size)
    ds_dpdd_train = ImageRestorationDataset(config.path_dpdd, "DPDD", "train", patch_size=config.patch_size)
    ds_rain_train = ImageRestorationDataset(config.path_rain13k, "Rain13K", "train", patch_size=config.patch_size)
    ds_sidd_train = ImageRestorationDataset(config.path_sidd, "SIDD", "train", patch_size=config.patch_size)
    # NOTE: HIDE is intentionally NOT included here. It has no official train
    # split and is used in the literature purely as a zero-shot cross-dataset
    # test set for GoPro-trained models -- training on it would make the HIDE
    # numbers in print_paper_tables incomparable to the Restormer/DiNAT-IR
    # baselines they're printed next to.

    full_train_pool = create_balanced_merged_dataset([ds_gopro_train, ds_dpdd_train, ds_rain_train, ds_sidd_train])
    train_dataset, val_dataset = split_train_val(full_train_pool, config.val_fraction, config.seed)

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True,
                               num_workers=config.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, num_workers=config.num_workers, pin_memory=True)

    print(f"\nTotal merged balanced training pool: {len(full_train_pool)} "
          f"(train={len(train_dataset)}, val={len(val_dataset)}, held out from TRAIN only)")

    model = SINANet(config).to(config.device)
    criterion = RestorationLoss(config).to(config.device)

    params, gflops = benchmark_model(model, config.device)

    trainer = ModelTrainer(config, model, train_loader, val_loader, criterion)
    trainer.train()

    print("\nCommencing interpretability extraction and inference across all benchmarks...")
    inferencer = ModelInferencer(config, model)
    results = {}

    test_datasets = {
        "GoPro": ImageRestorationDataset(config.path_gopro, "GoPro", "test", patch_size=config.patch_size),
        "HIDE": ImageRestorationDataset(config.path_hide, "HIDE", "test", patch_size=config.patch_size),
        "DPDD": ImageRestorationDataset(config.path_dpdd, "DPDD", "test", patch_size=config.patch_size),
        "SIDD": ImageRestorationDataset(config.path_sidd, "SIDD", "test", patch_size=config.patch_size),
        "Rain100H": ImageRestorationDataset(config.path_rain13k, "Rain13K", "test", subset="Rain100H", patch_size=config.patch_size),
        "Rain100L": ImageRestorationDataset(config.path_rain13k, "Rain13K", "test", subset="Rain100L", patch_size=config.patch_size),
        "Test2800": ImageRestorationDataset(config.path_rain13k, "Rain13K", "test", subset="Test2800", patch_size=config.patch_size),
        "Test1200": ImageRestorationDataset(config.path_rain13k, "Rain13K", "test", subset="Test1200", patch_size=config.patch_size),
        "Test100": ImageRestorationDataset(config.path_rain13k, "Rain13K", "test", subset="Test100", patch_size=config.patch_size),
    }

    for name, ds in test_datasets.items():
        loader = DataLoader(ds, batch_size=1, shuffle=False)
        results[name] = inferencer.inference(loader, name)

    print_paper_tables(results, params, gflops)


if __name__ == "__main__":
    main()
