import json
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf
import lightgbm as lgb
import onnxmltools
from onnxmltools.convert.common.data_types import FloatTensorType
import onnxruntime as ort

from src.wavelets import verify_idwt_roundtrip, causal_wavelet_transform
from src.labeling import triple_barrier_labels
from src.validation import purged_walk_forward_splits, evaluate_by_regime

ARTIFACTS_DIR = Path("artifacts")
WEB_DIR = Path("web")
ARTIFACTS_DIR.mkdir(exist_ok=True)
WEB_DIR.mkdir(exist_ok=True)


def build_dataset(ticker: str = "ES=F", period: str = "2y", interval: str = "1h"):
    df = yf.download(ticker, period=period, interval=interval, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()

    close_arr = df["Close"].to_numpy(dtype=np.float64)

    # 1. Verify IDWT round-trip integrity on raw price series
    idwt_check = verify_idwt_roundtrip(close_arr, wavelet="db4", level=3)
    assert idwt_check["passed"], f"IDWT round-trip failed: {idwt_check}"

    # 2. Causal rolling wavelet features (window=64 bars)
    denoised, wt_rows = causal_wavelet_transform(
        close_arr, window_size=64, wavelet="db4", level=3
    )
    df["denoised_close"] = denoised
    wt_df = pd.DataFrame(
        [r if r is not None else {} for r in wt_rows], index=df.index
    )

    # 3. Standard causal return/volatility features
    df["log_ret_1"] = np.log(df["Close"] / df["Close"].shift(1))
    df["log_ret_5"] = np.log(df["Close"] / df["Close"].shift(5))
    df["vol_20"] = df["log_ret_1"].rolling(20).std()
    df["hl_range"] = (df["High"] - df["Low"]) / df["Close"]
    df["wt_denoised_ret"] = np.log(
        wt_df["wt_denoised_val"] / wt_df["wt_denoised_val"].shift(1)
    )

    # 4. Triple Barrier labels
    tb = triple_barrier_labels(
        df["Close"], vol_span=20, pt_mult=1.5, sl_mult=1.5, max_holding=12
    )

    full = pd.concat([df, wt_df, tb], axis=1)
    feature_cols = [
        "log_ret_1",
        "log_ret_5",
        "vol_20",
        "hl_range",
        "wt_denoised_slope",
        "wt_residual",
        "wt_denoised_ret",
        "wt_approx_energy_ratio",
        "wt_d1_energy_ratio",
        "wt_d2_energy_ratio",
        "wt_d3_energy_ratio",
    ]
    clean = full.dropna(subset=feature_cols + ["label", "t1_ts"]).copy()
    # Map {-1, 0, 1} -> {0, 1, 2} for multiclass LightGBM/ONNX
    clean["target"] = (clean["label"] + 1).astype(int)
    return clean, feature_cols, idwt_check


def export_and_verify_onnx(model, X_sample: np.ndarray, feature_cols: list) -> dict:
    initial_type = [("float_input", FloatTensorType([None, len(feature_cols)]))]
    onnx_model = onnxmltools.convert_lightgbm(
        model,
        initial_types=initial_type,
        target_opset=12,
        zipmap=False,
    )
    onnx_path = ARTIFACTS_DIR / "signal_model.onnx"
    onnxmltools.utils.save_model(onnx_model, str(onnx_path))

    # Parity check against onnxruntime (same runtime engine used by C#/.NET)
    sess = ort.InferenceSession(str(onnx_path))
    input_name = sess.get_inputs()[0].name
    ort_outputs = sess.run(None, {input_name: X_sample.astype(np.float32)})
    ort_probs = np.asarray(ort_outputs[1], dtype=np.float64)
    lgb_probs = model.predict_proba(X_sample)

    max_diff = float(np.max(np.abs(lgb_probs - ort_probs)))
    spec = {
        "model_file": str(onnx_path),
        "input_name": input_name,
        "input_dtype": "float32",
        "input_shape": ["batch_size", len(feature_cols)],
        "feature_order": feature_cols,
        "class_mapping": {"0": "short (-1)", "1": "neutral (0)", "2": "long (+1)"},
        "onnx_parity_max_diff": max_diff,
        "parity_passed": max_diff < 1e-4,
    }
    (ARTIFACTS_DIR / "model_spec.json").write_text(json.dumps(spec, indent=2))
    return spec

def run():
    df, feature_cols, idwt_check = build_dataset()
    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df["target"].to_numpy(dtype=int)
    # Timestamp-safe remapping of barrier touch positions onto post-dropna index
    t1 = df.index.searchsorted(pd.Index(df["t1_ts"]))
    vol = df["vol"].to_numpy(dtype=np.float64)

    oof_preds, oof_probs, oof_true, oof_vol = [], [], [], []
    params = dict(
        n_estimators=200,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=15,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )

    for train_idx, test_idx in purged_walk_forward_splits(len(df), t1, n_splits=5):
        clf = lgb.LGBMClassifier(**params)
        clf.fit(X[train_idx], y[train_idx])
        oof_preds.append(clf.predict(X[test_idx]))
        oof_probs.append(clf.predict_proba(X[test_idx]))
        oof_true.append(y[test_idx])
        oof_vol.append(vol[test_idx])

    regime_metrics = evaluate_by_regime(
        np.concatenate(oof_true),
        np.concatenate(oof_preds),
        np.vstack(oof_probs),
        np.concatenate(oof_vol),
    )

    # Fit final model on full dataset & export ONNX
    final_model = lgb.LGBMClassifier(**params)
    final_model.fit(X, y)
    onnx_spec = export_and_verify_onnx(final_model, X[-100:], feature_cols)

    # Export lightweight JSON for both artifacts/ and web/ (static Vercel deploy)
    tail = df.tail(250)
    dashboard_payload = {
        "idwt_verification": idwt_check,
        "regime_metrics": regime_metrics,
        "onnx_spec": onnx_spec,
        "series": [
            {
                "ts": str(ts),
                "close": round(float(row["Close"]), 2),
                "denoised": round(float(row["denoised_close"]), 2),
                "label": int(row["label"]),
                "d1_energy": round(float(row["wt_d1_energy_ratio"]), 4),
            }
            for ts, row in tail.iterrows()
        ],
    }
    payload_str = json.dumps(dashboard_payload, indent=2)
    (ARTIFACTS_DIR / "dashboard_data.json").write_text(payload_str)
    (WEB_DIR / "dashboard_data.json").write_text(payload_str)
    print("Pipeline complete. Regime metrics:", json.dumps(regime_metrics, indent=2))


if __name__ == "__main__":
    run()