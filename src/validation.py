import numpy as np
import pandas as pd
from typing import Iterator, Tuple
from sklearn.metrics import accuracy_score, f1_score, log_loss


def purged_walk_forward_splits(
    n_samples: int,
    t1_idx: np.ndarray,
    n_splits: int = 5,
    min_train_size: int = 500,
    embargo_bars: int = 12,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """
    Expanding walk-forward splits with label purging:
    Any training observation whose Triple Barrier event (t1_idx) extends
    into the test window is purged to eliminate overlapping-label leakage.
    """
    test_size = (n_samples - min_train_size) // n_splits
    for k in range(n_splits):
        test_start = min_train_size + k * test_size
        test_end = min(test_start + test_size, n_samples)

        raw_train = np.arange(0, max(0, test_start - embargo_bars))
        # Purge training rows whose outcome wasn't known before test_start
        purged_train = raw_train[t1_idx[raw_train] < test_start]
        test_idx = np.arange(test_start, test_end)

        if len(purged_train) > 50 and len(test_idx) > 20:
            yield purged_train, test_idx


def evaluate_by_regime(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    vol_series: np.ndarray,
) -> dict:
    """
    Evaluates out-of-sample performance overall and split across
    Low-Volatility vs. High-Volatility market regimes.
    """
    median_vol = np.nanmedian(vol_series)
    regimes = {
        "overall": np.ones(len(y_true), dtype=bool),
        "low_vol_regime": vol_series <= median_vol,
        "high_vol_regime": vol_series > median_vol,
    }

    report = {}
    for name, mask in regimes.items():
        if mask.sum() < 10:
            continue
        report[name] = {
            "samples": int(mask.sum()),
            "accuracy": round(float(accuracy_score(y_true[mask], y_pred[mask])), 4),
            "macro_f1": round(
                float(f1_score(y_true[mask], y_pred[mask], average="macro")), 4
            ),
            "log_loss": round(
                float(log_loss(y_true[mask], y_prob[mask], labels=[0, 1, 2])), 4
            ),
        }
    return report