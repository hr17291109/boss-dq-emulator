import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from getdist import MCSamples, plots
from chain_io import read_chain

LABELS = {"delta_v": r"\Delta V_{\rm max}", "Vmax_threshold": r"V_{\rm max,th}"}

class MCMCResult:
    labels: list
    params: list
    chi2_col: str
    X: np.ndarray               # accepted galaxy-halo connection parameter list
    chi2: np.ndarray            # accepted chi square list
    Xr: np.ndarray              # rejected galaxy-halo connection parameter list
    chi2r: np.ndarray           # rejected chi square list
    xmin: np.ndarray
    chi2min: float
    mean: np.ndarray
    cov: np.ndarray
    n_reject: int
    n_accept: int

    def __init__(self, chain_path, others_path):
        ch = read_chain(chain_path)
        self.chi2_col = ch.columns[-1]
        self.params = [c for c in ch.columns if c != self.chi2_col]
        self.labels = [LABELS.get(p, p) for p in self.params]

        self.X = ch[self.params].values.astype(float)
        self.chi2 = ch[self.chi2_col].values.astype(float)

        ot = read_chain(others_path)
        self.Xr = ot[self.params].values.astype(float)
        self.chi2r = ot[self.chi2_col].values.astype(float)

        imin = int(np.argmin(self.chi2))
        self.xmin, self.chi2min = self.X[imin], self.chi2[imin]
        self.mean = self.X.mean(axis=0)
        self.cov = np.cov(self.X, rowvar=False)

        n_rej = len(self.Xr)
        self.n_reject, self.n_accept = n_rej, len(self.X) - 1 - n_rej
        self.acceptance = self.n_accept / (len(self.X) - 1)
        dup = int((self.X[1:] == self.X[:-1]).all(axis=1).sum())
        if dup != n_rej:
            raise ValueError(f"duplicated rows ({dup}) != others rows ({n_rej})")

    def post_burn(self, nburn=0):
        if not 0 <= nburn <= len(self.X) - 2:
            raise ValueError(f"nburn={nburn} is out of range for a chain of {len(self.X)} rows")
        return self.X[nburn:], self.chi2[nburn:]

    def prop_next_run(self, n_start=4, spread=2.0, jitter=1.0, nburn=0):
        X, _ = self.post_burn(nburn)
        cov = np.cov(X, rowvar=False)
        d = self.X.shape[1]
        Sigma_prop = (2.38 ** 2 / d) * cov

        w, v = np.linalg.eigh(cov)
        sig = np.sqrt(w)
        wide, narrow = -1, 0
        offs = np.linspace(-spread, spread, n_start)
        sgn = np.where(np.arange(n_start) % 2 == 0, 1.0, -1.0)
        starts = np.array([self.xmin
                           + o * sig[wide] * v[:, wide]
                           + s * jitter * sig[narrow] * v[:, narrow]
                           for o, s in zip(offs, sgn)])
        return Sigma_prop, starts

    def mcplot(self, pair=(0, 1), ax=None, savefig=None, nburn=0):
        i, j = [self.params.index(p) if isinstance(p, str) else p for p in pair]
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 6))
        sel = np.ix_([i, j], [i, j])
        X, _ = self.post_burn(nburn)
        mean, cov = X.mean(axis=0), np.cov(X, rowvar=False)

        ax.scatter(self.Xr[:, i], self.Xr[:, j], s=14, c="0.65",
                    alpha=0.6, edgecolors="none",
                    label=f"rejected ({len(self.Xr)})")
        ax.scatter(self.X[:, i], self.X[:, j], s=26, c="royalblue",
                   edgecolors="k", linewidths=0.25, zorder=3,
                   label=f"accepted ({len(self.X)})")
        ax.plot(self.xmin[i], self.xmin[j], marker="*", ms=24, mfc="red",
                mec="k", mew=1.2, zorder=5,
                label=rf"minimum $\chi^2={self.chi2min:.3f}$")

        w, v = np.linalg.eigh(cov[sel])
        angle = np.degrees(np.arctan2(v[1, -1], v[0, -1]))
        for k, ls in [(1, "-"), (2, "--")]:
            ax.add_patch(Ellipse((mean[i], mean[j]),
                                 2 * k * np.sqrt(w[-1]), 2 * k * np.sqrt(w[0]),
                                 angle=angle, fill=False,
                                 color="crimson", lw=2, ls=ls, zorder=4))
        ax.plot([], [], color="crimson", label=rf"1, 2$\sigma$ (nburn={nburn})")

        ax.set_xlabel(f"${self.labels[i]}$")
        ax.set_ylabel(f"${self.labels[j]}$")
        ax.legend(fontsize=9, loc="best")
        if savefig:
            ax.figure.tight_layout()
            ax.figure.savefig(savefig, dpi=140, bbox_inches="tight")
        return ax

    def __repr__(self):
        return (f"MCMCResult(n={len(self.X)}, acceptance={self.acceptance:.3f}, "
                f"chi2min={self.chi2min:.3f})")

def format_step_covariance(C, key="step_covariance", fmt=".8g",
                           comment=None, current=None):
    C = 0.5 * (C + C.T)
    if np.linalg.eigvalsh(C).min() <= 0:
        raise ValueError(f"not positive definite: {np.linalg.eigvalsh(C)}")

    rounded = np.array([[float(f"{x:{fmt}}") for x in row] for row in C])
    if np.linalg.eigvalsh(rounded).min() <= 0:
        raise ValueError("rounding broke positive definiteness; increase precision")

    lines = []
    if comment:
        lines.append(f"# {comment}")
    if current is not None:
        ratio = np.sqrt(np.diag(C) / np.diag(np.asarray(current)))
        lines.append("# step size ratio (new/old): "
                     + ", ".join(f"{r:.2f}" for r in ratio))
    lines.append(f"{key}:")
    lines += ["  - [" + ", ".join(f"{x:{fmt}}" for x in row) + "]" for row in C]
    return "\n".join(lines)

def trace_plot(chains, nburn=0, savefig=None):
    first = chains[0]
    n_row = len(first.params) + 1
    fig, axes = plt.subplots(n_row, 1, figsize=(8, 2.2 * n_row), sharex=True)
    for k, c in enumerate(chains, 1):
        for i in range(len(first.params)):
            axes[i].plot(c.X[:, i], lw=0.7, label=f"chain {k}")
        axes[-1].plot(c.chi2, lw=0.7)
    for i, lab in enumerate(first.labels):
        axes[i].set_ylabel(f"${lab}$")
    axes[-1].set_ylabel(r"$\chi^2$")
    axes[-1].set_xlabel("step")
    if nburn > 0:
        for ax in axes:
            ax.axvline(nburn, color="r", ls="--", lw=1)
    if len(chains) > 1:
        axes[0].legend(fontsize=8, ncol=len(chains))
    if savefig:
        fig.tight_layout()
        fig.savefig(savefig, dpi=140, bbox_inches="tight")
    return fig, axes

def gd_mcplot(chains, nburnin=0, savefig=None):
    names = chains[0].params
    samples = [MCSamples(samples=c.X[nburnin:], names=c.params, labels=c.labels, label=f"chain {i}")
               for i, c in enumerate(chains, 1)]

    g = plots.get_single_plotter(width_inch=5, ratio=1)
    g.plot_2d(samples, names[0], names[1], filled=True)
    if savefig:
        g.export(savefig)
    return g

