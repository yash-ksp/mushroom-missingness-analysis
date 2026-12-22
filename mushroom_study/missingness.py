"""Per-column MCAR masking used in the baseline and robustness studies."""

import pandas as pd

def hide_values(frame, rng, rate):
    # Same per-column MCAR masking as the original notebook.
    mask = pd.DataFrame(False, index=frame.index, columns=frame.columns)
    for col in frame:
        observed = frame.index[frame[col].notna()]
        mask.loc[rng.choice(observed, int(len(observed)*rate), replace=False), col] = True
    return frame.mask(mask), int(mask.to_numpy().sum())


def benchmark_mask(frame, rng, rate=0.10):
    mask = pd.DataFrame(False, index=frame.index, columns=frame.columns)
    for col in frame:
        observed = frame.index[frame[col].notna()]
        mask.loc[rng.choice(observed, int(len(observed) * rate), replace=False), col] = True
    return frame.mask(mask), mask
