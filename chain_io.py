"""Read chain files written by halos_mcmc (with or without the # header)."""
from pathlib import Path
import pandas as pd

CHAIN_SUFFIXES    = ("_chain.dat", "_cov_chi2.dat")
REJECTED_SUFFIXES = ("_rejected.dat", "_others_cov_chi2.dat")
CHAIN_COLUMNS = ["delta_v", "Vmax_threshold", "chi2"]

def read_chain(path) -> pd.DataFrame:
    """Read a chain file. Lines starting with # are skipped."""
    df = pd.read_csv(path, sep=r"\s+", comment="#")
    df = df.rename(columns={"Vmax_threshould": "Vmax_threshold"})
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

def run_base(q, zbin, region, n_mc=1000, tag=None, outdir="output") -> Path:
    """output/Q1/HIGHZ_NGC_Q1_1000[_tag]  (= output_base in the config)."""
    name = f"{zbin}Z_{region}_Q{q}_{n_mc}"
    if tag:
        name += f"_{tag}"
    return Path(outdir) / f"Q{q}" / name


def find_output(base, suffixes) -> Path:
    """Return the first existing <base><suffix>."""
    for s in suffixes:
        p = Path(f"{base}{s}")
        if p.exists():
            return p
    raise FileNotFoundError(f"no output for {base} with {suffixes}")


def chain_file(base) -> Path:
    return find_output(base, CHAIN_SUFFIXES)


def rejected_file(base) -> Path:
    return find_output(base, REJECTED_SUFFIXES)