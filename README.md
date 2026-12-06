# SILVANet

SILVANet (SINA-Net v3) is an image restoration network for motion and defocus deblurring,
deraining and real denoising. It is a single-file, Kaggle-ready framework that covers data
discovery, training, full-resolution evaluation with the published protocols, explainability,
uncertainty and fidelity, ablations, and paper-ready tables and figures.

* `silvanet.py`: the framework (run `python silvanet.py --mode smoke` for a CPU self-test)
* `docs/ANALYSIS.md`: diagnosis of the v2 Kaggle log, Restormer limitations, design rationale, sources
* `legacy/sina_net_v2.py`: the previous SINA-Net v2 script, kept verbatim for reference
* `tests/test_silvanet.py`: 71 CPU unit tests, including DDP/torchrun runs, downloader and checkpoint tests (`python -m pytest -q tests/`)

## What is new

| Component | Restormer limitation it targets |
|---|---|
| **OSLA**, Orientation-Steered Line Attention | MDTA has no spatial or directional attention. Blur trajectories and rain streaks are oriented line processes. |
| **FLTA**, Footprint-Locked Transposed Attention | Global statistics make training and testing inconsistent (TLC measured 0.65 dB on GoPro). |
| **SW-FFN**, Short-Time-Fourier Wiener FFN | Processing is frequency-agnostic. Blur removes bands; rain and noise add bands. |
| **LQC**, Local Quadrature-Coherence skip gate | Skips are copied unconditionally, so residual degradation leaks into the decoder. |
| **Fidelity head + PW-TTA** | No indication of where the output may be wrong. |

Every component can be switched off, and the ablation suite (`--mode ablate`) measures each one
against the corresponding Restormer, FFTformer or v2 counterpart.

## Model size

| Model | Params (M) | GMACs @128x128 |
|---|---|---|
| Restormer (published) | 26.13 | 35.31 |
| SILVANet base (`dims=(48,96,192,384)`, default) | 15.28 | 13.94 |
| SILVANet large (`--dims "(64,128,256,512)"`, capacity-matched to Restormer) | 26.71 | 24.09 |

MACs include FFT and attention products (`FlopCounterMode` + analytic counts).

## Quick start (Kaggle, T4 x2)

Save `silvanet.py` into the working directory, then run it as a script so it can start one DDP
process per GPU (fp16 tensor cores; bf16 is used only on A100/H100/L4-class GPUs):

```bash
python silvanet.py --mode smoke
```

```bash
python silvanet.py --mode profile --task deblur
```

```bash
python silvanet.py --mode full --task deblur --total_iters 150000
```

```bash
python silvanet.py --mode ablate --task deblur --ablation_iters 20000
```

Datasets that are not attached are **downloaded automatically** (GoPro, HIDE, Rain13K with its five test sets, SIDD, DPDD; see `docs/ANALYSIS.md` section 4). Turn on Internet in the Kaggle notebook settings. Use `--task derain|denoise|defocus` for the other benchmarks. Dataset paths are auto-discovered
under `/kaggle/input` when the configured paths are empty. See `docs/ANALYSIS.md` for
multi-session resume (`--resume_from`) and the list of produced tables and figures.

## License

No license has been specified for this repository yet.
