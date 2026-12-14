import numpy as np
import pandas as pd


def triple_barrier_labels(
    close: pd.Series,
    vol_span: int = 20,
    pt_mult: float = 1.5,
    sl_mult: float = 1.5,
    max_holding: int = 12,
) -> pd.DataFrame:
    """
    Volatility-scaled Triple Barrier labeling.
    Returns DataFrame with columns: ['label', 't1_idx', 't1_ts', 'ret', 'vol'].
      label:  1 (profit-take hit), -1 (stop-loss hit), 0 (vertical timeout)
      t1_idx: integer positional index where the barrier was touched
      t1_ts:  timestamp where the barrier was touched (safe across dropna/reindexing)
    """
    log_ret = np.log(close / close.shift(1))
    vol = log_ret.ewm(span=vol_span, min_periods=vol_span).std()

    n = len(close)
    labels = np.full(n, np.nan)
    t1_idx = np.full(n, -1, dtype=int)
    t1_ts = pd.Series(pd.NaT, index=close.index, dtype=close.index.dtype)
    realized_ret = np.full(n, np.nan)

    prices = close.to_numpy()
    vols = vol.to_numpy()

    for i in range(vol_span, n - max_holding):
        v = vols[i]
        if np.isnan(v) or v <= 0:
            continue

        entry = prices[i]
        upper = entry * np.exp(pt_mult * v * np.sqrt(max_holding))
        lower = entry * np.exp(-sl_mult * v * np.sqrt(max_holding))

        hit_label = 0
        hit_pos = i + max_holding

        for j in range(i + 1, i + max_holding + 1):
            if prices[j] >= upper:
                hit_label = 1
                hit_pos = j
                break
            if prices[j] <= lower:
                hit_label = -1
                hit_pos = j
                break

        labels[i] = hit_label
        t1_idx[i] = hit_pos
        t1_ts.iloc[i] = close.index[hit_pos]
        realized_ret[i] = np.log(prices[hit_pos] / entry)

    return pd.DataFrame(
        {
            "label": labels,
            "t1_idx": t1_idx,
            "t1_ts": t1_ts,
            "ret": realized_ret,
            "vol": vols,
        },
        index=close.index,
    )