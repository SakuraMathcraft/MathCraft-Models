# MathCraft Models

Model assets for **MathCraft OCR**, the ONNX-only OCR runtime used by LaTeXSnipper.

MathCraft OCR recognizes formulae, text, and mixed mathematical documents with a compact ONNX model set. This repository provides the model release assets and the source package for the PyPI package `mathcraft-ocr` used by LaTeXSnipper.

## Quick Start

[![PyPI version](https://img.shields.io/pypi/v/mathcraft-ocr)](https://pypi.org/project/mathcraft-ocr/)
Source runtime version: `mathcraft-ocr 0.3.5`. The `fp32-v2` variant requires 0.3.4 or later. If PyPI offers an older version, [install from source](README_MATHCRAFT_OCR.md#installation).

Install the library and CLI without choosing an ONNX Runtime backend:

```powershell
pip install mathcraft-ocr
mathcraft --help
```

Install exactly one ONNX Runtime backend before running OCR inference.

CPU:

```powershell
pip install "mathcraft-ocr[cpu]"
```

CUDA 13 GPU (current PyPI default, Python 3.11+):

```powershell
pip install "mathcraft-ocr[gpu]"
```

CUDA 12 GPU:

```powershell
pip install "mathcraft-ocr[gpu-cu12]"
```

DirectML on Windows:

```powershell
pip install "mathcraft-ocr[directml]"
```

OpenVINO on Windows or Linux:

```powershell
pip install "mathcraft-ocr[openvino]"
```

Use only one ONNX Runtime backend in the same environment. Do not mix the CPU, CUDA/TensorRT, DirectML, or OpenVINO runtime distributions.

Standalone formula and mixed OCR select INT8 for the CPU Provider, FP16 for the CUDA Provider, and the original FP32 weights for TensorRT, DirectML, CoreML, and OpenVINO when available. Use `--formula-variant fp32` to select the original weights explicitly. Select `--formula-variant fp32-v2` or `MathCraftRuntime(formula_variant="fp32-v2")` for incremental FP32 on CPU, CUDA, TensorRT, DirectML, CoreML, or OpenVINO. CoreML execution and acceleration have not been verified on a Mac. Standalone installs require native libraries for the chosen Provider. LaTeXSnipper's offline CPU and NVIDIA GPU installers carry their edition's optimized model set and private runtime.

Upgrade the current release with a chosen backend:

```powershell
pip install -U "mathcraft-ocr[gpu]"
mathcraft --help
```

Check the runtime:

```powershell
mathcraft doctor --provider auto
mathcraft models check
mathcraft warmup --profile mixed --provider auto
```

Recognize an image:

```powershell
mathcraft ocr "C:\path\to\formula.png" --profile formula --provider auto --json
```

Mixed OCR to Markdown:

```powershell
mathcraft ocr "C:\path\to\page.png" --profile mixed --provider auto --output result.md
mathcraft ocr "C:\path\to\page.png" --profile mixed --provider auto --output-dir "D:\MathCraft\outputs"
```

When a file is written, the CLI prints the resolved output path:

```text
[MATHCRAFT_OUTPUT] written to D:\MathCraft\outputs\page.md
```

PowerShell custom model cache:

```powershell
$env:MATHCRAFT_HOME="D:\MathCraft\models"
mathcraft doctor --provider auto
```

Persistent user-level cache path:

```powershell
setx MATHCRAFT_HOME "D:\MathCraft\models"
```

Open a new terminal after `setx`.

Restore the default cache path:

```powershell
[Environment]::SetEnvironmentVariable("MATHCRAFT_HOME", $null, "User")
Remove-Item Env:\MATHCRAFT_HOME -ErrorAction SilentlyContinue
mathcraft doctor --provider auto
```

Open a new terminal after removing the persistent variable. The default root is platform-specific:

```text
Windows: %APPDATA%\MathCraft\models
macOS: ~/Library/Application Support/LaTeXSnipper/MathCraft/models
Linux: ${XDG_DATA_HOME:-~/.local/share}/LaTeXSnipper/MathCraft/models
```

## Python API

```python
from mathcraft_ocr import MathCraftRuntime

runtime = MathCraftRuntime(provider_preference="auto")
result = runtime.recognize_mixed(r"C:\path\to\page.png")

print(result.text)
for block in result.blocks:
    print(block.role, block.kind, block.text[:80])
```

## Profiles

| Profile | Use Case | Output |
| --- | --- | --- |
| `formula` | Formula screenshots | LaTeX formula text |
| `text` | Plain text OCR | Text |
| `mixed` | Text + formula documents | Markdown-ready structured text |

## Runtime Release Notes

`mathcraft-ocr 0.3.5` improves formula cropping and polarity handling in framed screenshots and refines segmentation for compact fractions and multiline equations. Mixed recognition can recover Chinese text in supported fraction and script layouts and in piecewise conditions, separate prose from formulas, and attach recognized equation numbers with `\tag{...}`.

`mathcraft-ocr 0.3.4` adds the optional incremental FP32 formula recognizer to MathCraft Models v2.0.0. The decoder reuses self- and cross-attention KV caches and keeps them on the GPU when CUDA is available in the CUDA or TensorRT session chain. Mixed OCR uses the original FP32 formula detector and the shared text models. The automatic variant selection and the formula models bundled in each desktop edition stay the same.

`mathcraft-ocr 0.3.3` adds MathCraft Models v2.0.0 weights. The CPU Provider selects INT8 formula detection and recognition with incremental KV caching. The NVIDIA CUDA Provider selects FP16 detection and a fused decoder with device-resident KV caching. Standalone CLI and Python callers can select the original FP32 formula models and other supported Providers. Each offline desktop edition bundles its own optimized formula models and the common text models.

`mathcraft-ocr 0.3.2` speeds up CUDA formula decoding and model initialization, improves dark-background formula and mixed-document recognition, and makes wide-formula segmentation safer for matrices and scripts. It also hardens model-cache validation, resumable downloads, and UTF-8 worker/CLI protocols, and fixes tiny-image text detection. JSONL requests require `"protocol": 1` and a non-empty string `id`. The active `v1.0.0` model weights are unchanged.

`mathcraft-ocr 0.3.0–0.3.1` improves failure diagnostics across recognition and warmup. JSONL worker errors preserve the original exception type, message, and traceback; failed warmup components also retain exception types and tracebacks, including the original error chain when cache repair fails. Host applications can use these details to provide clear runtime logs while keeping user-facing messages concise. Successful recognition behavior and the active `v1.0.0` ONNX graphs and weights are unchanged.

`mathcraft-ocr 0.2.9` modernizes the runtime and dependency contract without changing the active `v1.0.0` ONNX graphs or weights. The package now supports Python 3.10-3.13 and current NumPy, Pillow, and ONNX Runtime lines; provider selection covers CUDA, TensorRT, DirectML, CoreML, OpenVINO, and CPU with explicit ordering and provider options. ONNX Runtime failure fallback is disabled during session creation and execution, active providers are verified after initialization, and TensorRT remains an explicit choice because its first-use engine build can be expensive while CUDA and platform-native accelerators remain suitable automatic defaults.

`mathcraft-ocr 0.2.8` makes GPU identity session-bound and verifiable. CUDA, TensorRT, and DirectML sessions now receive an explicit `device_id`; native ONNX Runtime and RapidOCR sessions validate the active provider and device after initialization, while doctor, warmup, and serialized provider information expose the resolved device ID, name, UUID, and verification state. Hardware reporting and recognition batch sizing consequently follow the GPU actually selected for inference rather than the first adapter returned by the operating system. The active `v1.0.0` ONNX graphs and weights are unchanged.

`mathcraft-ocr 0.2.7` makes explicit GPU execution strict instead of silently falling back to CPU. ONNX Runtime fallback is disabled for native and RapidOCR sessions, unavailable or mismatched GPU providers now fail with a provider-specific error, and these failures are no longer misclassified as damaged model files. Automatic provider selection can still choose CPU when no supported GPU provider is available. The active `v1.0.0` ONNX graphs and weights are unchanged.

`mathcraft-ocr 0.2.6` improves formula, mixed-document, and PDF OCR without changing the active `v1.0.0` ONNX graphs or weights. Formula-dominant mixed images reuse the whole-image multiline recognition core; document reconstruction better handles narrow columns, midline formula continuations, table-of-contents page numbers, and dense mathematical fragments; greedy decoding removes completed rows and stops sustained token loops, yielding approximately 35–40% faster normal PDF recognition with more stable formula-dense latency; and formula-only warmup now loads only the formula recognizer.

`mathcraft-ocr 0.2.5` improves multiline formula recognition by retaining aligned short continuation rows, excluding dark screenshot frames, and comparing uncertain wide-line segments with whole-line recognition. The `v1.0.0` formula-recognition asset now uses the MathCraft-owned `mathcraft-formula-rec` identity in its configuration; the ONNX graphs and weights are unchanged.

`mathcraft-ocr 0.2.4` fixes DirectML provider handling for RapidOCR text recognition. CUDA and TensorRT providers enable CUDA runtime options, DirectML enables DirectML runtime options, and CPU remains CPU-only. The active `v1.0.0` ONNX model asset set is unchanged.

`mathcraft-ocr 0.2.3` fixes cross-platform hardware sizing. Memory detection now uses optional `psutil`, Windows API, POSIX `sysconf`, and macOS `vm_stat`, so CPU batch sizing no longer falls back to Windows-only memory data on Linux or macOS. It also moves the default writable model cache to platform-native user data locations on macOS and Linux.

Earlier `0.2.x` releases improved runtime-side formula post-processing without changing the active `v1.0.0` ONNX model asset set. They keep compact fraction expressions whole, avoid splitting matrix-like wide formulas, add relation-aware `aligned` output, and retry severe segmented-line artifacts with safer whole-line or whole-image recognition.

## Model Set

Active release: [`v2.0.0`](https://github.com/SakuraMathcraft/MathCraft-Models/releases/tag/v2.0.0)

| Model set | Provider | Package assets |
| --- | --- | --- |
| CPU INT8 formula OCR | CPU | `mathcraft-formula-det-cpu-int8.zip`, `mathcraft-formula-rec-cpu-int8.zip` |
| CUDA FP16 formula OCR | NVIDIA CUDA | `mathcraft-formula-det-cuda-fp16.zip`, `mathcraft-formula-rec-cuda-fp16.zip` |
| Incremental FP32 formula recognition | CPU, CUDA, TensorRT, DirectML, CoreML, OpenVINO | `mathcraft-formula-rec-fp32-v2.zip` |
| Common text OCR | Shared | `mathcraft-text-det.zip`, `mathcraft-text-rec.zip` |

`models.v2.json` records the individual weight files and their source URLs.
`SHA256SUMS.txt` provides archive-level integrity checks. Standalone OCR loads
the chosen formula models and any common text models required by the profile.
The standalone catalog also declares the original FP32 archives for developer use.

Default writable model root:

```text
Windows: %APPDATA%\MathCraft\models
macOS: ~/Library/Application Support/LaTeXSnipper/MathCraft/models
Linux: ${XDG_DATA_HOME:-~/.local/share}/LaTeXSnipper/MathCraft/models
```

The runtime verifies model files against the manifest SHA-256 digests before initialization. Missing or corrupt model folders are repaired automatically by downloading only the affected model asset.

Interrupted downloads are resumable. Partial archives are stored under the active writable model root:

```text
<MATHCRAFT_HOME>\.downloads\<model_id>-<content_sha256>.zip.part
```

After a model archive is fully downloaded, verified, and extracted, the `.part` file is removed automatically.

## Results

The examples below are generated from MathCraft's structured block output. Boxes show detected roles, order, column metadata, score, and layout flags.

### Abstract Algebra, page 18

Formula-heavy English mathematical prose with dense inline and display formulae.

<img width="1700" height="2200" alt="debug_blocks" src="https://github.com/user-attachments/assets/855d0694-4068-4e32-ac5e-80f0c4178332" />

### Dynamics journal, page 5

Formula-dominant journal page with display equations, anchors, labels, headers, and page numbers.

<img width="1700" height="2200" alt="debug_blocks" src="https://github.com/user-attachments/assets/b1498ee9-32fd-4d56-bbfb-876881758587" />

### Chinese lecture note, page 1

Chinese mathematical document page with mixed text and formula blocks.

<img width="1654" height="2339" alt="debug_blocks" src="https://github.com/user-attachments/assets/5d153b2d-d089-4ee2-9ee7-c7f52eb099c9" />

### Limits and series, page 1

Sparse title/cover-style page used to check layout stability.

<img width="1221" height="1898" alt="debug_blocks" src="https://github.com/user-attachments/assets/6c6404e0-bea4-4811-b135-feff3a063a18" />

## Reproducible Benchmarks

| Benchmark | Scale | Reported result |
| --- | ---: | --- |
| UniMER-Test | 23,757 formulas | BLEU-4 `0.7946`; official CDM `0.9288` |
| MathWriting test | 7,644 samples | BLEU-4 `0.5467`; official CDM `0.750`; render success `98.63%` |
| OpenStax mixed pages | 200 pages | `0` failures, `0` empty outputs; median `6.65 s/page` |

All recorded runs used `CUDAExecutionProvider`. The datasets cover different tasks and protocols, so the rows are not a model-ranking comparison.

![Published-context UniMER-Test BLEU comparison](benchmarks/figures/unimer_public_bleu_comparison.png)

See the [benchmark report, charts, provenance, and reproduction notes](benchmarks/README.md).

## Why It Is Stable

- ONNX Runtime only, no active PyTorch inference dependency.
- Stable MathCraft-owned model IDs and folders.
- Manifest-based file checks and cache repair.
- Resumable model downloads for slow or interrupted networks.
- Formula detection before text OCR.
- Structured blocks for headings, paragraphs, display formulae, headers, page numbers, and columns.

## LaTeXSnipper

LaTeXSnipper already integrates MathCraft OCR. Normal users do not need to install this package manually.
