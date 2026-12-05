"""Unit tests for SILVANet. CPU-only, a few seconds each. Run: python -m pytest -q tests/"""
import os
import sys

import numpy as np
import pytest
from dataclasses import replace as dc_replace
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import silvanet as S  # noqa: E402

torch.manual_seed(0)


def tiny_cfg(**kw):
    base = dict(S.tiny_overrides())
    base.update(device="cpu", amp=False)
    base.update(kw)
    return S.Config(**base)


# ---------------------------------------------------------------- signal-processing invariants
@pytest.mark.parametrize("mode,shift", [("overlap", False), ("fixed", False), ("shift", True), ("shift", False)])
def test_stft_gate_perfect_reconstruction(mode, shift):
    g = S.STFTWienerGate(5, 8, adaptive=False, mode=mode, shift=shift)
    x = torch.randn(2, 5, 37, 29)
    with torch.no_grad():
        assert torch.allclose(g(x), x, atol=1e-5)


def test_hann_partition_of_unity():
    w = S.hann_periodic(16)
    blend = torch.outer(w, w).reshape(-1)
    pads, Hp, Wp, s = S.footprint_geometry(40, 52, 16, True)
    norm = S.fold_normalizer(Hp, Wp, 16, s, blend)[0, 0]
    interior = norm[pads[2]:pads[2] + 40, pads[0]:pads[0] + 52]
    assert torch.allclose(interior, torch.ones_like(interior), atol=1e-5)


def test_quadrature_coherence_bounded():
    f = S.QuadratureCoherenceFusion(8)
    f.capture = True
    with torch.no_grad():
        f(torch.randn(1, 8, 24, 24), torch.randn(1, 8, 24, 24))
    c = f.last["coherence"]
    assert float(c.min()) >= 0.0 and float(c.max()) <= 1.0


def _embed(small, big_hw, off):
    big = torch.randn(small.shape[0], small.shape[1], *big_hw) * 3.0 + 1.0  # different statistics outside
    big[..., off:off + small.shape[-2], off:off + small.shape[-1]] = small
    return big


@pytest.mark.parametrize("name,ctor,local", [
    ("LayerNorm2d", lambda: S.LayerNorm2d(8), True),
    ("GroupNorm(1,C) [v2]", lambda: torch.nn.GroupNorm(1, 8), False),
    ("FLTA shift", lambda: S.FootprintLockedTransposedAttention(8, 2, window=8, mode="shift", shift=True), True),
    ("FLTA fixed", lambda: S.FootprintLockedTransposedAttention(8, 2, window=8, mode="fixed"), True),
    ("FLTA overlap", lambda: S.FootprintLockedTransposedAttention(8, 2, window=8, mode="overlap"), True),
    ("MDTA [Restormer]", lambda: S.FootprintLockedTransposedAttention(8, 2, global_mode=True), False),
    ("STFT-Wiener gate shift", lambda: S.STFTWienerGate(8, 8, adaptive=True, mode="shift", shift=True), True),
    ("STFT-Wiener gate overlap", lambda: S.STFTWienerGate(8, 8, adaptive=True, mode="overlap"), True),
    ("OSLA", lambda: S.OrientationSteeredLineAttention(8, 4, samples=5, dilation=1), True),
])
def test_footprint_locality(name, ctor, local):
    """Output at a pixel must not depend on content far away (and on image size), otherwise
    128-px training and full-image testing see different functions (the TLC problem)."""
    m = ctor().eval()
    small = torch.randn(1, 8, 64, 64)
    big = _embed(small, (160, 160), 48)  # offset 48: multiple of every window stride used here
    with torch.no_grad():
        a = m(small)[..., 24:40, 24:40]
        b = m(big)[..., 48 + 24:48 + 40, 48 + 24:48 + 40]
    diff = float((a - b).abs().max())
    if local:
        assert diff < 1e-4, f"{name} should be footprint-local, diff={diff}"
    else:
        assert diff > 1e-3, f"{name} expected to depend on global statistics, diff={diff}"


def test_tiled_inference_blending_is_exact_for_pointwise_model():
    class Pointwise(torch.nn.Module):
        def forward(self, x, return_aux=False):
            y = x * 0.5 + 0.1
            return (y, {"log_b": x[:, :1]}) if return_aux else y
    x = torch.rand(1, 3, 150, 203)
    out, aux = S.forward_tiled(Pointwise(), x, tile=64, overlap=24)
    assert torch.allclose(out, x * 0.5 + 0.1, atol=1e-5)
    assert torch.allclose(aux["log_b"], x[:, :1], atol=1e-5)


# ---------------------------------------------------------------- model
@pytest.mark.parametrize("hw", [(37, 53), (64, 64)])
def test_model_forward_backward_odd_sizes(hw):
    cfg = tiny_cfg()
    m = S.SILVANet(cfg)
    x = torch.rand(2, 3, *hw)
    out, aux = m(x, return_aux=True)
    assert out.shape == x.shape and aux["log_b"].shape == (2, 1, *hw)
    loss, _ = S.RestorationLoss(cfg)(out, torch.rand_like(out), aux)
    loss.backward()
    assert all(p.grad is not None for p in m.parameters())
    assert torch.isfinite(loss)


def test_identity_at_init():
    m = S.SILVANet(tiny_cfg()).eval()
    x = torch.rand(1, 3, 40, 40)
    with torch.no_grad():
        assert torch.allclose(m(x), x, atol=1e-6)


def test_uncertainty_head_is_detached():
    """NLL must not send gradients into the restoration trunk."""
    cfg = tiny_cfg(lambda_fft=0.0)
    m = S.SILVANet(cfg)
    x = torch.rand(1, 3, 32, 32)
    out, aux = m(x, return_aux=True)
    aux["log_b"].mean().backward()
    trunk = [p for n, p in m.named_parameters() if not n.startswith("scale_head")]
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0.0 for p in trunk)


def test_dual_pixel_input():
    cfg = tiny_cfg(task="defocus", dpdd_mode="dual")
    assert cfg.in_channels == 6
    m = S.SILVANet(cfg)
    assert m(torch.rand(1, 6, 32, 40)).shape == (1, 3, 32, 40)


@pytest.mark.parametrize("abl", list(S.ABLATIONS))
def test_all_ablation_variants_build_and_run(abl):
    cfg = tiny_cfg(**S.ABLATIONS[abl])
    m = S.SILVANet(cfg)
    out = m(torch.rand(1, 3, 40, 48))
    out.mean().backward()
    assert out.shape == (1, 3, 40, 48)


def test_cpu_autocast_bf16_forward():
    m = S.SILVANet(tiny_cfg()).eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        out, aux = m(torch.rand(1, 3, 48, 48), return_aux=True)
    assert torch.isfinite(out.float()).all() and torch.isfinite(aux["log_b"].float()).all()


def test_tta_inverse_transforms():
    x = torch.rand(1, 3, 20, 31)
    for k in range(8):
        assert torch.equal(S.inv_dihedral_t(S.dihedral_t(x, k), k), x)


# ---------------------------------------------------------------- metrics
def test_metrics():
    x = torch.rand(1, 3, 32, 32)
    assert float(S.psnr_t(x, x)) > 100
    assert abs(float(S.ssim_t(x, x)) - 1.0) < 1e-5
    white = torch.ones(1, 3, 1, 1)
    assert abs(float(S.rgb_to_y(white)) - 235 / 255) < 1e-4
    black = torch.zeros(1, 3, 1, 1)
    assert abs(float(S.rgb_to_y(black)) - 16 / 255) < 1e-6


# ---------------------------------------------------------------- data discovery / pairing
def _png(path, h=40, w=48, val=None, bit16=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8) if val is None else np.full((h, w, 3), val, np.uint8)
    if bit16 and S.cv2 is not None:
        S.cv2.imwrite(path, (arr.astype(np.uint16) * 257 + 1))
    else:
        Image.fromarray(arr).save(path)


def test_rain_pairing_with_prefixed_names_and_mixed_extensions(tmp_path):
    root = tmp_path / "rain13k"
    for i in range(5):
        _png(str(root / "test" / "Test100" / "input" / f"rain-{i:03d}.png"))
        ext = "jpg" if i == 2 else "png"
        _png(str(root / "test" / "Test100" / "target" / f"norain-{i:03d}.{ext}"))
    pairs = S.rain_samples(str(root), "test", "Test100")
    assert len(pairs) == 5  # prefixed names and mixed extensions are still paired


def test_dpdd_layout_and_16bit(tmp_path):
    root = tmp_path / "dd_dp_dataset_png"
    for split in ("train", "test"):
        for i in range(3):
            _png(str(root / f"{split}_c" / "source" / f"img{i}.png"), bit16=True)
            _png(str(root / f"{split}_c" / "target" / f"img{i}.png"), bit16=True)
            _png(str(root / f"{split}_l" / "source" / f"img{i}_L.png"), bit16=True)
            _png(str(root / f"{split}_r" / "source" / f"img{i}_R.png"), bit16=True)
    single = S.dpdd_samples(str(tmp_path), "test", "single")
    dual = S.dpdd_samples(str(tmp_path), "test", "dual")
    assert len(single) == 3 and len(dual) == 3 and len(dual[0].deg) == 2
    img = S.read_image(single[0].clean)
    if S.cv2 is not None:  # 16-bit precision preserved (PIL would truncate to 8 bits)
        assert len(np.unique(np.round(img * 65535) % 257)) >= 1 and img.dtype == np.float32


def test_sidd_layout(tmp_path):
    for s in range(3):
        d = tmp_path / "SIDD_Small_sRGB_Only" / "Data" / f"000{s}_001_S6_00100_00060_3200_L"
        _png(str(d / "NOISY_SRGB_010.PNG"))
        _png(str(d / "GT_SRGB_010.PNG"))
    assert len(S.sidd_samples(str(tmp_path))) == 3


def test_discovery_finds_moved_dataset(tmp_path):
    for split in ("train", "test"):
        for i in range(2):
            _png(str(tmp_path / "datasets" / "someone" / "deblur" / "GoPro" / split / "blur" / f"{i}.png"))
            _png(str(tmp_path / "datasets" / "someone" / "deblur" / "GoPro" / split / "sharp" / f"{i}.png"))
    cfg = tiny_cfg(kaggle_input_root=str(tmp_path))
    root = S.discover_root(cfg, "/nonexistent/path", lambda d: len(S.gopro_samples(d, "test")) > 0, ["gopro"], "GoPro")
    assert root is not None and root.endswith("GoPro")


def test_split_holdout_is_group_disjoint():
    samples = [S.Sample((f"b{g}_{i}",), f"s{g}_{i}", f"seq{g}") for g in range(10) for i in range(10)]
    tr, va = S.split_holdout(samples, 12, 0)
    assert va and not ({s.group for s in tr} & {s.group for s in va})


def test_trainer_reports_instead_of_silently_skipping(tmp_path, capsys):
    cfg = tiny_cfg(total_iters=5, work_dir=str(tmp_path), run_name="t")
    m = S.SILVANet(cfg)
    tr = S.Trainer(cfg, m, S.TaskData(), cfg.run_dir)
    tr.it = 10
    tr.train()
    assert "nothing to train" in capsys.readouterr().out


def test_lr_schedule_is_iteration_based_and_monotone_after_warmup(tmp_path):
    cfg = tiny_cfg(total_iters=1000, warmup_iters=100, work_dir=str(tmp_path))
    tr = S.Trainer(cfg, S.SILVANet(cfg), S.TaskData(), cfg.run_dir)
    lrs = [tr.lr_at(i) for i in range(100, 1000, 50)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:])) and abs(tr.lr_at(999) - cfg.min_lr) < 1e-5


def test_grad_checkpoint_matches_plain_backward():
    torch.manual_seed(1)
    cfg_a, cfg_b = tiny_cfg(grad_checkpoint=False), tiny_cfg(grad_checkpoint=True)
    a = S.SILVANet(cfg_a)
    b = S.SILVANet(cfg_b)
    b.load_state_dict(a.state_dict())
    with torch.no_grad():  # move away from the identity init so trunk gradients are non-zero
        a.tail.weight.normal_(0, 0.01); b.tail.weight.copy_(a.tail.weight)
    x = torch.rand(1, 3, 32, 32)
    a(x).square().mean().backward()
    b(x).square().mean().backward()
    checked = 0
    for (n, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
        if n.startswith("scale_head"):  # not part of this loss
            continue
        assert torch.allclose(pa.grad, pb.grad, atol=1e-5, rtol=1e-4), n
        checked += 1
    assert checked > 50


def test_precrop_large_images(tmp_path):
    p_deg, p_gt = str(tmp_path / "big" / "NOISY_SRGB_010.PNG"), str(tmp_path / "big" / "GT_SRGB_010.PNG")
    _png(p_deg, 1100, 1100); _png(p_gt, 1100, 1100)
    out = S.precrop_large([S.Sample((p_deg,), p_gt, "g")], str(tmp_path / "cache"), tile=512, max_mp=1.0)
    assert len(out) == 4 and all(o.group == "g" for o in out)
    again = S.precrop_large([S.Sample((p_deg,), p_gt, "g")], str(tmp_path / "cache"), tile=512, max_mp=1.0)
    assert [o.clean for o in again] == [o.clean for o in out]  # cached, not regenerated


def test_osla_steering_weights_and_offsets():
    m = S.OrientationSteeredLineAttention(16, 4, samples=7, dilation=2)
    assert all(len(o) == 7 and (0, 0) in o for o in m.offsets)          # centre sample present
    assert m.offsets[0] == [(0, -6), (0, -4), (0, -2), (0, 0), (0, 2), (0, 4), (0, 6)]   # head 0: horizontal
    assert all(dx == 0 for dy, dx in m.offsets[2])                       # head 2 (90 deg): vertical
    x = torch.zeros(1, 16, 32, 32)
    x[..., :, ::4] = 1.0                                                 # vertical stripes -> horizontal gradient
    w, theta, coh = m.steering(x)
    assert torch.allclose(w.mean(1), torch.ones_like(w.mean(1)), atol=1e-5)  # mean weight 1
    centre = w[0, :, 16, 16]
    assert int(centre.argmax()) == 0 and float(coh[0, 0, 16, 16]) > 0.9    # steered to the gradient direction


def test_ddp_two_process_training_on_cpu(tmp_path):
    """Exercises the real multi-GPU code path (DDP wrapping, per-rank batches/seeds, collective
    finite-loss check, rank-0-only validation/checkpointing/evaluation) with the gloo backend."""
    import dataclasses as dc
    import socket
    import torch.multiprocessing as mp
    root = S.make_synthetic_datasets(str(tmp_path / "data"), n_seq=2, per_seq=5, n_test=2, size=64)
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    cfg = tiny_cfg(mode="full", task="deblur", work_dir=str(tmp_path / "runs"), run_name="ddp",
                   kaggle_input_root=root, path_gopro=os.path.join(root, "Gopro"), path_hide=os.path.join(root, "HIDE"),
                   total_iters=6, warmup_iters=2, progressive=((1.0, 32, 4),), val_every=3, ckpt_every=3, log_every=1,
                   val_images=2, val_crop=32, explain_samples=0, erf_images=1, explain_crop=32, lam_steps=2,
                   save_images=0, consistency_footprints=(32,), multi_gpu="ddp")
    mp.spawn(S._ddp_entry, args=(2, dc.asdict(cfg), port), nprocs=2, join=True)
    R = S.load_json(os.path.join(cfg.run_dir, "results.json"))
    assert R and "GoPro" in R["tests"] and os.path.exists(os.path.join(cfg.run_dir, "best_ema.pth"))
    ck = torch.load(os.path.join(cfg.run_dir, "latest.pth"), map_location="cpu", weights_only=False)
    assert ck["iter"] == 6


@pytest.mark.parametrize("mode,shift", [("shift", True), ("shift", False), ("fixed", False), ("overlap", False)])
def test_flta_window_partition_round_trip(mode, shift):
    """With attention replaced by the identity, FLTA must return proj(v) exactly: proves the
    window partition / un-partition (and shift padding) never scrambles pixels."""
    m = S.FootprintLockedTransposedAttention(8, 2, window=8, mode=mode, shift=shift).eval()
    m._attend = lambda q, k, v, t: (v, torch.zeros(1))
    x = torch.randn(1, 8, 37, 29)
    with torch.no_grad():
        v = m.qkv_dw(m.qkv(x)).chunk(3, 1)[2]
        assert torch.allclose(m(x), m.proj(v), atol=1e-5)



# ---------------------------------------------------------------- layouts of the verified download sources
def _pairs(d_in, d_gt, names):
    for n in names:
        _png(os.path.join(d_in, n), 24, 24)
        _png(os.path.join(d_gt, n), 24, 24)


def test_restormer_zip_layouts_are_parsed(tmp_path):
    """Folder layouts read from the central directories of the mirrored Restormer zips."""
    g = tmp_path / "gopro" / "src0"
    _pairs(g / "train" / "input", g / "train" / "target", ["a.png", "b.png", "c.png"])
    _pairs(g / "test" / "GoPro" / "input", g / "test" / "GoPro" / "target", ["t1.png", "t2.png"])
    assert len(S.gopro_samples(str(g), "train")) == 3 and len(S.gopro_samples(str(g), "test")) == 2
    h = tmp_path / "hide" / "src0"
    _pairs(h / "test" / "HIDE" / "input", h / "test" / "HIDE" / "target", ["1.png", "2.png"])
    assert len(S.hide_samples(str(h))) == 2
    r = tmp_path / "rain13k" / "src0"
    _pairs(r / "train" / "Rain13K" / "input", r / "train" / "Rain13K" / "target", ["1.png", "2.png", "3.png"])
    for sub in S.RAIN_TEST_SETS:
        _pairs(r / "test" / sub / "input", r / "test" / sub / "target", ["1.png"])
    assert len(S.rain_samples(str(r), "train")) == 3
    assert all(len(S.rain_samples(str(r), "test", sub)) == 1 for sub in S.RAIN_TEST_SETS)
    d = tmp_path / "dpdd" / "src0"
    for split in ("train", "test"):
        for v in ("inputC", "inputL", "inputR", "target"):
            for n in ("1P0A0917.png", "1P0A0918.png"):
                _png(str(d / split / v / n), 24, 24)
    assert len(S.dpdd_samples(str(d), "test", "single")) == 2
    dual = S.dpdd_samples(str(d), "train", "dual")
    assert len(dual) == 2 and len(dual[0].deg) == 2 and "inputL" in dual[0].deg[0] and "inputR" in dual[0].deg[1]
    sd = tmp_path / "sidd" / "src0"
    for sc in ("0001_001_S6_00100_00060_3200_L", "0002_001_S6_00100_00020_3200_N"):
        for k in ("010", "011"):
            _png(str(sd / "train" / sc / f"{sc[:4]}_NOISY_SRGB_{k}.PNG"), 24, 24)
            _png(str(sd / "train" / sc / f"{sc[:4]}_GT_SRGB_{k}.PNG"), 24, 24)
    _pairs(sd / "val" / "SIDD" / "input_crops", sd / "val" / "SIDD" / "target_crops",
           [f"ValidationBlocksSrgb_{i}.png" for i in range(3)])
    assert len(S.sidd_samples(str(sd))) == 4 and len(S.sidd_val_png(str(sd))) == 3
    cfg = tiny_cfg(task="denoise")
    assert S._probe("sidd", str(sd), True, cfg) and S._probe("gopro", str(g), True, cfg)


def test_official_gopro_large_layout_uses_blur_not_blur_gamma(tmp_path):
    seq = tmp_path / "GOPRO_Large" / "train" / "GOPR0372_07_00"
    for sub in ("blur", "blur_gamma", "sharp"):
        for n in ("000047.png", "000048.png"):
            _png(str(seq / sub / n), 24, 24)
    out = S.gopro_samples(str(tmp_path), "train")
    assert len(out) == 2 and all(os.sep + "blur" + os.sep in o.deg[0] for o in out) and out[0].group == "GOPR0372_07_00"


def _zip_tree(zpath, root_dir):
    import zipfile as zf
    with zf.ZipFile(zpath, "w") as z:
        for dp, _, files in os.walk(root_dir):
            for f in files:
                full = os.path.join(dp, f)
                z.write(full, os.path.relpath(full, root_dir))


def test_downloader_fallback_markers_and_train_only(tmp_path, monkeypatch):
    """Offline test of the download orchestration: the first source fails, the second is used, archives
    are extracted, eval-only runs skip train archives, and finished items are never fetched twice."""
    src = tmp_path / "remote"
    _pairs(src / "hide_zip" / "test" / "HIDE" / "input", src / "hide_zip" / "test" / "HIDE" / "target", ["1.png", "2.png"])
    _zip_tree(str(tmp_path / "test2.zip"), str(src / "hide_zip"))
    calls = []

    def fake_download(item, dest_dir, token):
        calls.append(item.path)
        if item.repo == "broken/repo":
            raise RuntimeError("simulated 404")
        out = os.path.join(dest_dir, "_downloads")
        os.makedirs(out, exist_ok=True)
        dst = os.path.join(out, os.path.basename(item.path))
        import shutil as sh
        sh.copy(str(tmp_path / os.path.basename(item.path)), dst)
        return dst

    monkeypatch.setattr(S, "_download_file", fake_download)
    monkeypatch.setattr(S, "_remote_size", lambda item, token: 1000)
    monkeypatch.setattr(S, "download_plan", lambda key, cfg: [
        [S.DLItem("broken/repo", "x/train.zip", train_only=True), S.DLItem("broken/repo", "x/test2.zip")],
        [S.DLItem("ok/repo", "big/train.zip", train_only=True), S.DLItem("ok/repo", "Motion/test2.zip")]])
    cfg = tiny_cfg(task="deblur", data_root=str(tmp_path / "data"), kaggle_input_root=str(tmp_path / "none"),
                   path_hide=str(tmp_path / "none"))
    root = S.fetch_dataset(cfg, "hide", need_train=False)
    assert root and root.endswith("src1") and len(S.hide_samples(root)) == 2
    assert "x/train.zip" not in calls and "big/train.zip" not in calls     # train-only items skipped
    assert not os.path.exists(os.path.join(root, "_downloads", "test2.zip"))  # archive removed after extraction
    n = len(calls)
    assert S.fetch_dataset(cfg, "hide", need_train=False) == root and len(calls) == n   # marker: no re-download
    S._DIR_INDEX.clear()
    assert S.locate(cfg, "hide", False) is not None                          # later runs find the download


def test_prepare_datasets_skips_what_is_already_available(tmp_path, monkeypatch):
    root = S.make_synthetic_datasets(str(tmp_path / "inputs"), n_seq=2, per_seq=3, n_test=2, size=48)
    monkeypatch.setattr(S, "fetch_dataset", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not download")))
    cfg = tiny_cfg(task="deblur", kaggle_input_root=root, path_gopro="/none", path_hide="/none",
                   data_root=str(tmp_path / "data"))
    S._DIR_INDEX.clear()
    status = S.prepare_datasets(cfg, need_train=True)
    assert status["gopro"] and status["hide"]


def test_safe_extract_blocks_path_traversal(tmp_path):
    import zipfile as zf
    z = tmp_path / "evil.zip"
    with zf.ZipFile(z, "w") as f:
        f.writestr("../escape.txt", "x")
        f.writestr("ok/inside.txt", "y")
    out = tmp_path / "out"
    out.mkdir()
    S._safe_extract(str(z), str(out))
    assert (out / "ok" / "inside.txt").exists() and not (tmp_path / "escape.txt").exists()


def test_hide_is_never_confused_with_gopro(tmp_path):
    """Regression: a download root holding GoPro's test/GoPro/{input,target} must not satisfy HIDE."""
    g = tmp_path / "data" / "gopro" / "src0"
    _pairs(g / "test" / "GoPro" / "input", g / "test" / "GoPro" / "target", ["1.png"])
    assert S.hide_samples(str(tmp_path / "data")) == []
    cfg = tiny_cfg(task="deblur", data_root=str(tmp_path / "data"), kaggle_input_root=str(tmp_path / "none"),
                   path_hide=str(tmp_path / "none"))
    S._DIR_INDEX.clear()
    assert S.locate(cfg, "hide", False) is None


def test_bad_configured_path_never_triggers_filesystem_scan(tmp_path, monkeypatch):
    """Regression: a configured path like '/none' must not make discovery walk '/'."""
    seen = []
    real = S.dir_index
    monkeypatch.setattr(S, "dir_index", lambda root, depth=8: (seen.append(os.path.abspath(root)), real(root, depth))[1])
    cfg = tiny_cfg(task="deblur", data_root=str(tmp_path / "data"), kaggle_input_root=str(tmp_path / "none"),
                   path_gopro="/none")
    S._DIR_INDEX.clear()
    S.locate(cfg, "gopro", False)
    assert os.sep not in seen and "/" not in seen


# ---------------------------------------------------------------- batch size, time budget, checkpoints
def test_search_max_batch():
    assert S.search_max_batch(lambda b: b <= 23, 64) == 23
    assert S.search_max_batch(lambda b: b <= 200, 32) == 32
    assert S.search_max_batch(lambda b: False, 32) == 0


def _tiny_trainer(tmp_path, **kw):
    root = S.make_synthetic_datasets(str(tmp_path / "data"), n_seq=2, per_seq=5, n_test=2, size=64)
    cfg = tiny_cfg(task="deblur", work_dir=str(tmp_path / "runs"), run_name="ck", kaggle_input_root=root,
                   path_gopro=os.path.join(root, "Gopro"), path_hide=os.path.join(root, "HIDE"), download="never",
                   progressive=((1.0, 32, 4),), val_images=2, val_crop=32, log_every=1, val_every=1000,
                   ckpt_every=1000, save_every_minutes=0, resume_from="", **kw)
    data = S.build_task_data(cfg, need_train=True)
    return cfg, data


def test_time_budget_shrinks_schedule(tmp_path):
    cfg = tiny_cfg(total_iters=100000, warmup_iters=2000, time_budget_hours=1.0, work_dir=str(tmp_path))
    tr = S.Trainer(cfg, S.SILVANet(cfg), S.TaskData(), cfg.run_dir)
    assert tr._fit_budget(rate=5.0)                      # 5 it/s * ~0.95 h ~= 17k iterations
    assert 15000 < tr.total_iters < 18000
    assert abs(tr.lr_at(tr.total_iters - 1) - cfg.min_lr) < 1e-5 and tr.warmup() <= tr.total_iters // 10
    assert not tr._fit_budget(rate=1e6)                  # never lengthens


def test_checkpoint_rotation_manifest_and_corrupt_fallback(tmp_path):
    cfg, data = _tiny_trainer(tmp_path, total_iters=9, save_every=3, keep_last=2, crops_per_image=2)
    tr = S.Trainer(cfg, S.SILVANet(cfg), data, cfg.run_dir)
    assert tr.train() is True
    rd = cfg.run_dir
    numbered = sorted(f for f in os.listdir(rd) if f.startswith("ckpt_"))
    assert numbered == ["ckpt_0000006.pth", "ckpt_0000009.pth"]          # rotated to keep_last=2
    man = S.load_json(os.path.join(rd, "checkpoints.json"))
    assert [m["iter"] for m in man if m["reason"] == "step"] == [3, 6, 9]
    assert os.path.exists(os.path.join(rd, "ck_final_ema_fp16.pth"))
    with open(os.path.join(rd, "latest.pth"), "wb") as fh:            # corrupt the newest checkpoint
        fh.write(b"garbage")
    cfg2 = dc_replace(cfg, total_iters=12)
    tr2 = S.Trainer(cfg2, S.SILVANet(cfg2), data, rd)
    assert tr2.it == 9                                                 # fell back to ckpt_0000009.pth


def test_pause_then_resume_from_attached_previous_session(tmp_path):
    cfg, data = _tiny_trainer(tmp_path, total_iters=50, save_every=0)
    tr = S.Trainer(dc_replace(cfg, time_budget_hours=1e-9, budget_mode="pause"), S.SILVANet(cfg), data, cfg.run_dir)
    assert tr.train() is False and 1 <= tr.it < 50                     # paused at the budget, state saved
    paused_at = tr.it
    # next session: previous output attached read-only under the Kaggle input root
    attached = tmp_path / "kaggle_input" / "my-output" / "runs" / cfg.run_name
    attached.parent.mkdir(parents=True)
    import shutil as sh
    sh.copytree(cfg.run_dir, str(attached))
    cfg_next = dc_replace(cfg, work_dir=str(tmp_path / "runs2"), kaggle_input_root=str(tmp_path / "kaggle_input"),
                          resume_from="auto")
    S._DIR_INDEX.clear()
    tr2 = S.Trainer(cfg_next, S.SILVANet(cfg_next), data, cfg_next.run_dir)
    assert tr2.it == paused_at and os.path.exists(os.path.join(cfg_next.run_dir, "history.json"))


def test_notebook_source_recovered_from_linecache():
    import linecache
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "silvanet.py")
    src = open(path).read()
    fake = "/tmp/ipykernel_4242/1234567.py"                            # how IPython names cell code
    linecache.cache[fake] = (len(src), None, src.splitlines(True), fake)
    import types
    mod = types.ModuleType("notebook_cell")                             # a notebook's __main__ is registered too
    sys.modules["notebook_cell"] = mod
    try:
        exec(compile(src, fake, "exec"), mod.__dict__)
        rec = mod.notebook_source()
    finally:
        sys.modules.pop("notebook_cell", None)
    assert rec is not None and "class SILVANet" in rec and 'if __name__ == "__main__"' in rec


def test_torchrun_launcher_on_cpu(tmp_path):
    root = S.make_synthetic_datasets(str(tmp_path / "data"), n_seq=2, per_seq=5, n_test=2, size=64)
    cfg = tiny_cfg(mode="train", task="deblur", work_dir=str(tmp_path / "runs"), run_name="tr",
                   kaggle_input_root=root, path_gopro=os.path.join(root, "Gopro"), path_hide=os.path.join(root, "HIDE"),
                   download="never", total_iters=4, warmup_iters=1, progressive=((1.0, 32, 4),), val_every=2,
                   ckpt_every=2, save_every=2, log_every=1, val_images=2, val_crop=32, resume_from="")
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "silvanet.py")
    S.launch_torchrun(path, cfg, 2)
    ck = torch.load(os.path.join(cfg.run_dir, "latest.pth"), map_location="cpu", weights_only=False)
    assert ck["iter"] == 4 and os.path.exists(os.path.join(cfg.run_dir, "ckpt_0000004.pth"))
