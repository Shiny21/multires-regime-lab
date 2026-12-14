# MultiRes Regime Lab

**Live Interactive Signal Explorer:** https://multires-regime-lab-web.vercel.app

A quantitative time-series research pipeline combining **causal multi-resolution wavelet denoising**, **volatility-scaled Triple Barrier labeling**, and **purged walk-forward gradient boosting** exported to **ONNX** for cross-runtime inference.

---

## Overview

Financial price series contain overlapping regimes: high-frequency microstructure noise, short-term mean reversion, and multi-session directional trends. Standard smoothing filters (moving averages, full-series wavelets) either introduce lag or leak future observations into historical training windows.

This repository implements an end-to-end, leakage-guarded research workflow:
1. **Causal Multi-Resolution Wavelet Processing (`src/wavelets.py`):** Applies Daubechies-4 (`db4`, level 3) Discrete Wavelet Transform (DWT) soft-thresholding inside a strictly causal rolling window (`W = 64` bars), reading only the right-hand boundary to maintain exact parity with bar-by-bar live execution.
2. **Dynamic Triple Barrier Labeling (`src/labeling.py`):** Labels observations (`+1` long, `-1` short, `0` timeout) using EWMA volatility-scaled profit-take and stop-loss barriers while recording exact barrier-touch timestamps (`t1_ts`).
3. **Purged & Embargoed Walk-Forward Validation (`src/validation.py`):** Evaluates out-of-sample generalization across low- and high-volatility regimes while purging any training sample whose label horizon overlaps the test fold.
4. **Cross-Runtime ONNX Export (`src/pipeline.py`):** Exports the trained LightGBM classifier to `artifacts/signal_model.onnx` (`zipmap=False`) with automated `onnxruntime` probability parity verification and a deterministic feature contract (`artifacts/model_spec.json`).

---

## Integrity & Leakage Guards

Automated checks in `tests/test_integrity.py` enforce two invariants:
* **IDWT Round-Trip Integrity:** Verifies perfect reconstruction (`DWT → IDWT`) within `max_abs_error <= 1e-10` (`1.00e-11` observed on `ES=F` 1h bars).
* **Zero Look-Ahead Bias:** Perturbs future prices (`t > cutoff`) by `+500.0` and asserts bit-for-bit identical wavelet outputs for all `t <= cutoff`.

---

## Cross-Runtime Inference Contract

`artifacts/model_spec.json` defines the input/output contract for non-Python runtimes (such as C#/.NET via `Microsoft.ML.OnnxRuntime`):

* **Input Tensor:** `float_input` (`float32`, shape `[batch_size, 11]`)
* **Feature Order:** `log_ret_1`, `log_ret_5`, `vol_20`, `hl_range`, `wt_denoised_slope`, `wt_residual`, `wt_denoised_ret`, `wt_approx_energy_ratio`, `wt_d1_energy_ratio`, `wt_d2_energy_ratio`, `wt_d3_energy_ratio`
* **Output Probabilities:** `[P(short), P(neutral), P(long)]` (`onnx_parity_max_diff = 1.28e-7`)

```csharp
// Example C# consumption with Microsoft.ML.OnnxRuntime
using var session = new InferenceSession("artifacts/signal_model.onnx");
var inputTensor = new DenseTensor<float>(features, new[] { 1, 11 });
var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor("float_input", inputTensor) };
using var results = session.Run(inputs);
float[] probabilities = results.Last().AsEnumerable<float>().ToArray();