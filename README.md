# EuroSAT Satellite Land-Use Classification & On-Orbit Quantization Benchmark

Combined experiment for **STAR.VISION 2027 Winter Internship** prep: fine-tuning a lightweight **MobileNetV3-Small** model on **EuroSAT** (RGB satellite/aerial land-use imagery) and benchmarking post-training dynamic **INT8** quantization on CPU.

## Benchmark Results (CPU)

| Variant | Checkpoint Size | Avg Latency (CPU) | Size Delta | Latency Delta |
| :--- | :---: | :---: | :---: | :---: |
| FP32 (Baseline) | 5.96 MB | 15.08 ms/img | — | — |
| Dynamic INT8 (`torch.quantization.quantize_dynamic`) | 4.24 MB | 17.55 ms/img | -28.8% | -16.4% (slower) |

## Key Takeaway & Migration Notes
Dynamic INT8 reduced checkpoint size by **28.8%**, but on this CPU setup average latency increased from **15.08 ms/img** to **17.55 ms/img** (a **-16.4%** change in speed), showing why edge/on-orbit quantization must be profiled on target hardware rather than assumed faster.

PyTorch emitted deprecation/migration notices during this run:
- Eager-mode quantization APIs (`torch.ao.quantization.quantize`, `torch.ao.quantization.quantize_dynamic`) should migrate toward `torchao` eager `quantize_`.
- FX graph-mode quantization (`prepare_fx` / `convert_fx`) should migrate toward `torchao` PT2E (`prepare_pt2e` / `convert_pt2e`, see `pytorch/ao#2259`).
- Quantized tensor creation helpers producing `torch.quint8`, `torch.qint8`, and `torch.qint32` are slated for removal in a future PyTorch release (see PyTorch issue `#184982`).

## Project Structure
- `satellite_classifier.ipynb` — Dataset loading, MobileNetV3-Small training/evaluation, and FP32 checkpoint export.
- `edge_quantization_benchmark.py` (or notebook cells) — Dynamic INT8 quantization, file-size check, and latency timing.
- `README.md` — Summary, metrics, and migration notes.
