"""Read chain files written by halos_mcmc (with or without the # header)."""
from pathlib import Path
import pandas as pd

CHAIN_COLUMNS = ["delta_v", "Vmax_threshould", "chi2"]


def read_chain(path) -> pd.DataFrame:
    """Read a chain file. Lines starting with # are skipped."""
    df = pd.read_csv(path, sep=r"\s+", comment="#")
    if list(df.columns) != CHAIN_COLUMNS:
        raise ValueError(f"{path}: unexpected columns {list(df.columns)}")
    if df.isna().any().any():
        raise ValueError(f"{path}: incomplete rows (truncated run?)")
    return df


def read_chain_meta(path) -> dict:
    """Return the '# key: value' header as a dict. Empty for old files."""
    meta = {}
    with open(path) as f:
        for line in f:
            if not line.startswith("#"):
                break
            key = None
            for tok in line[1:].split():
                if tok.endswith(":"):
                    key = tok[:-1]
                    meta[key] = []
                elif key is not None:
                    meta[key].append(tok)
    return {k: " ".join(v) for k, v in meta.items()}