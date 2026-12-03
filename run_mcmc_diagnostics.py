import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from blackjax.diagnostics import potential_scale_reduction
import plot_ghc_mcmc as pgm
from chain_io import chain_file, rejected_file

RHAT_TARGET = 1.01

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Diagnostics for the galaxy-halo connection MCMC",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("bases", nargs="+",
                   help="output_base of each chain (without suffixes such as _chain.dat); "
                        "R-hat is computed when two or more are given")
    p.add_argument("--nburn", type=int, default=0,
                   help="number of initial steps to discard as burn-in")
    p.add_argument("--n-start", type=int, default=4,
                   help="number of start points for the next run")
    p.add_argument("--spread", type=float, default=2.0,
                   help="range of start points along the ridge (major axis), in units of sigma")
    p.add_argument("--jitter", type=float, default=1.0,
                   help="offset of start points perpendicular to the ridge, in units of sigma")
    p.add_argument("--propose", action="store_true",
                   help="also print the proposed covariance and start points for each chain "
                        "when two or more chains are given")
    p.add_argument("--n-seg", type=int, default=4,
                   help="number of segments used to check stationarity")
    p.add_argument("--figdir", default="figs", help="output directory for figures")
    p.add_argument("--no-plot", action="store_true", help="do not make figures")
    return p.parse_args(argv)

def fmt(params, values, spec=".2f"):
    return ", ".join(f"{p}={v:{spec}}" for p, v in zip(params, values))

def header_step_cov(path):
    with open(path) as f:
        for line in f:
            if not line.startswith("#"):
                break
            if line.startswith("# step_cov:"):
                a, b, c = map(float, line.split(":", 1)[1].split())
                return np.array([[a, b], [b, c]])
    return None

def widths_corr(C):
    s = np.sqrt(np.diag(C))
    return s, C[0, 1] / (s[0] * s[1])

def report_segments(c, n_seg):
    edges = np.linspace(0, len(c.X), n_seg + 1).astype(int)
    print(f"  segments (whole chain, {n_seg} parts):")
    for a, b in zip(edges[:-1], edges[1:]):
        m, s = c.X[a:b].mean(axis=0), c.X[a:b].std(axis=0)
        txt = ", ".join(f"{p}={mi:.2f}±{si:.2f}" for p, mi, si in zip(c.params, m, s))
        print(f"    [{a:5d}, {b:5d})  {txt}  chi2={c.chi2[a:b].mean():.2f}")

def report_chain(k, base, c, args):
    X, chi2 = c.post_burn(args.nburn)
    print(f"[chain {k}] {base}")
    print(f"  rows={len(c.X)}  acceptance={c.acceptance:.4f}"
          f"  (accepted {c.n_accept}, rejected {c.n_reject})")
    n_out = int(np.sum(~np.isfinite(c.chi2r)))
    print(f"  proposals outside prior (chi2=inf): {n_out}")
    print(f"  chi2 min = {c.chi2min:.4f} at " + fmt(c.params, c.xmin))
    print(f"  after burn-in (nburn={args.nburn}, n={len(X)}): mean " + fmt(c.params, X.mean(axis=0))
          + f", chi2 mean={chi2.mean():.2f}")
    if X.shape[1] == 2:
        s, r = widths_corr(np.cov(X, rowvar=False))
        print(f"  posterior sd: " + fmt(c.params, s) + f", corr={r:.4f}")
    report_segments(c, args.n_seg)

def report_proposal(base, c, args):
    Sigma, starts = c.prop_next_run(args.n_start, args.spread, args.jitter, nburn=args.nburn)
    print(f"  proposed step_covariance (order: {', '.join(c.params)}):")
    print(pgm.format_step_covariance(Sigma))
    cur = header_step_cov(chain_file(base))
    if cur is not None and Sigma.shape == (2, 2):
        s_c, r_c = widths_corr(cur)
        s_p, r_p = widths_corr(Sigma)
        ratio = s_p / s_c
        print("  step width ratio (proposed/current): " + fmt(c.params, ratio)
              + f"   corr {r_c:.4f} -> {r_p:.4f}")
        if np.all((ratio > 0.7) & (ratio < 1.5)):
            print("  -> ratio within 0.7-1.5: current step_cov can be kept")
        else:
            print("  -> ratio outside 0.7-1.5: use the proposed step_covariance")
    print("  next start points:")
    for k, s in enumerate(starts, 1):
        print(f"    start {k}: " + fmt(c.params, s, ".1f"))

def report_rhat(chains, nburn):
    from blackjax.diagnostics import potential_scale_reduction  # 重いので必要なときだけ

    n = min(len(c.X) for c in chains)
    if n - nburn < 2:
        raise ValueError(f"nburn={nburn} leaves too few samples (shortest chain: {n} rows)")
    arr = np.stack([c.X[nburn:n] for c in chains])
    rhat = np.asarray(potential_scale_reduction(arr))
    if len({len(c.X) for c in chains}) > 1:
        print(f"  (chains truncated to the shortest length: {n} rows)")
    ok = "OK" if np.all(rhat < RHAT_TARGET) else f"NOT converged (target < {RHAT_TARGET})"
    print(f"R-hat (blackjax, R itself; {len(chains)} chains, nburn={nburn}): "
          + fmt(chains[0].params, rhat, ".4f") + f"  -> {ok}")

def fig_stem(bases):
    names = [Path(b).name for b in bases]
    if len(names) == 1:
        return names[0]
    return os.path.commonprefix(names).rstrip("_") + "_all"

def make_plots(chains, bases, args):
    out = Path(args.figdir)
    out.mkdir(parents=True, exist_ok=True)
    stem = fig_stem(bases)
    saved = []

    f = out / f"{stem}_trace.png"
    pgm.trace_plot(chains, nburn=args.nburn, savefig=f)
    saved.append(f)
    for base, c in zip(bases, chains):
        f = out / f"{Path(base).name}_scatter.png"
        c.mcplot(pair=(0, 1), nburn=args.nburn, savefig=f)
        saved.append(f)
    f = out / f"{stem}_contour.png"
    pgm.gd_mcplot(chains, nburnin=args.nburn, savefig=str(f))
    saved.append(f)

    plt.close("all")
    print("figures:")
    for f in saved:
        print(f"  {f}")

def main(argv=None):
    args = parse_args(argv)
    chains = [pgm.MCMCResult(chain_file(b), rejected_file(b)) for b in args.bases]
    for c in chains:
        c.post_burn(args.nburn)

    for k, (base, c) in enumerate(zip(args.bases, chains), 1):
        report_chain(k, base, c, args)
        if len(chains) == 1 or args.propose:
            report_proposal(base, c, args)
        print()

    if len(chains) >= 2:
        report_rhat(chains, args.nburn)
    else:
        print("R-hat: needs 2 or more chains")

    if not args.no_plot:
        make_plots(chains, args.bases, args)

if __name__ == "__main__":
    main()
