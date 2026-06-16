"""
experiments.py  —  Part 3

All five paper experiments for the hybrid CV-MDI / TF-QKD network study.
Imports only from hybrid_simulator.py (Part 1) and topology_rates.py (Part 2).
No physics-model calls here — all rates come through the RateCache.

Reviewer caveats addressed explicitly
--------------------------------------
RC1  Delay-mode (deadline_drop=False) can hide overload because requests
     that never finish are excluded from the delay sample.  Every delay/CDF
     run (Exp B, Exp E) prints and saves `unfinished_frac` = unfinished_post
     / arrivals_post.  If this fraction is material (> 5 %), the plot title
     and CSV flag it so reviewers cannot claim the mean delay looks fine
     because we ignored the ones that never completed.

RC2  Links are rebuilt inside the λ / distance loop (cheap via cache).
     Buffer state is reset inside HybridNetworkSimulator.run() (Part 1 fix),
     so each (seed, parameter-point) combination is independent.

Experiments
-----------
A  Outage probability  vs offered load λ   (3 architectures)
B  Mean + P95 delay    vs offered load λ   (3 architectures + per-flow hybrid)
C  Outage probability  vs backbone distance (hybrid vs dv_backbone)
D  Outage probability  vs access distance  (hybrid only — cross-layer insight)
E  Per-flow delay CDF  at λ = 0.5, 1.0    (hybrid only — fairness)

Output files
------------
exp_A_outage_vs_lambda.png / exp_A_results.csv
exp_B_delay_vs_lambda.png  / exp_B_perflow_delay.png / exp_B_results.csv
exp_C_outage_vs_backbone_km.png / exp_C_results.csv
exp_D_access_bottleneck.png / exp_D_access_rate.png / exp_D_results.csv
exp_E_delay_cdf_lam{X}.png / exp_E_fairness.csv
"""

from __future__ import annotations

import csv
import sys
import warnings
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from hybrid_simulator import HybridNetworkSimulator, LinkSpec, FlowSpec
from topology_rates import (
    RateCache, build_link_specs, build_flow_specs,
    run_all_sanity_checks,
    LINK_ACCESS_0, LINK_BB_0,
    DEFAULT_PULSE_RATE_HZ,
)

# =============================================================================
# CONFIG  — change only here, nowhere else
# =============================================================================

# Simulation
T_S        : int   = 50_000
WARMUP_S   : int   = 5_000
SEEDS      : list  = [1, 2, 3, 4, 5]
DT_S       : float = 1.0
DEADLINE_S : float = 2000.0
BUFFER_CAP : float = 1e9

# Traffic
SMALL_BITS : float = 1e6
LARGE_BITS : float = 10e6
P_LARGE    : float = 0.20

# Sweep ranges
LAMBDAS       : np.ndarray = np.linspace(0.05, 2.0, 16)   # Exp A, B
BACKBONE_KMS  : list[float] = [60.0, 80.0, 100.0, 120.0, 150.0]   # Exp C
ACCESS_KMS    : list[float] = [2.0, 5.0, 10.0, 15.0, 20.0, 25.0]  # Exp D
LAMBDA_CDF    : list[float] = [0.5, 1.0]                            # Exp E

# Default distances
BACKBONE_KM_DEFAULT : float = 100.0
ACCESS_KM_DEFAULT   : float = 10.0

# Architectures
ARCHITECTURES : list[str] = ["hybrid", "dv_backbone", "all_cv"]

# Plot style per architecture
ARCH_STYLE: dict[str, dict] = {
    "hybrid"     : dict(color="#1a5bbf", lw=2.0, ls="-",  marker="o", label="Hybrid (TF backbone)"),
    "dv_backbone": dict(color="#cc0000", lw=2.0, ls="--", marker="s", label="DV-MDI backbone"),
    "all_cv"     : dict(color="#888888", lw=1.5, ls=":",  marker="^", label="All CV-MDI (floor)"),
}
FLOW_COLORS = ["#1a5bbf", "#cc0000", "#e07800"]

# RC1 threshold: flag unfinished fraction above this in plots/CSV
UNFINISHED_WARN_FRAC: float = 0.05

# Output directory (same folder as this script by default;
# overridden at runtime via --outdir)
OUT_DIR = _HERE


# =============================================================================
# Shared helpers
# =============================================================================

def _flow_kwargs(small=SMALL_BITS, large=LARGE_BITS, p=P_LARGE):
    return dict(small_bits=small, large_bits=large, p_large=p)


def _make_sim(links: list[LinkSpec], flows: list[FlowSpec],
              enable_deadline_drop: bool, seed: int) -> HybridNetworkSimulator:
    return HybridNetworkSimulator(
        links=links, flows=flows,
        dt_s=DT_S, deadline_s=DEADLINE_S,
        enable_deadline_drop=enable_deadline_drop,
        seed=seed,
    )


def _multi_seed_run(
    links               : list[LinkSpec],
    flows               : list[FlowSpec],
    seeds               : list[int],
    enable_deadline_drop: bool,
) -> dict:
    """
    Run one (links, flows) configuration across all seeds.

    Returns
    -------
    {
      outage_mean / outage_std          — from deadline-drop runs
      delay_mean  / delay_std           — mean of per-seed mean delays
      p95_mean    / p95_std             — mean of per-seed p95 delays
      unfinished_frac_mean              — RC1: mean unfinished fraction
      unfinished_frac_std               — RC1: std  unfinished fraction
      per_flow_outage_mean              — {flow_id: mean outage across seeds}
      per_flow_delay_mean               — {flow_id: mean delay  across seeds}
      all_delays                        — flat list, all seeds (for ECDF)
      all_arrivals_mean                 — mean arrivals/seed (sanity)
    }

    Note: `links` are rebuilt outside this function (cheap via cache).
    Buffer reset is handled inside HybridNetworkSimulator.run() (Part 1 FIX 2).
    """
    outages, delays, p95s = [], [], []
    unfinished_fracs      = []
    per_flow_outage: dict[int, list[float]] = {}
    per_flow_delay : dict[int, list[float]] = {}
    all_delays     : list[float]            = []
    arrivals_list  : list[int]              = []

    for sd in seeds:
        sim = _make_sim(links, flows, enable_deadline_drop, sd)
        res = sim.run(T_s=T_S, warmup_s=WARMUP_S)
        agg = res["aggregate"]

        arr = agg["arrivals_post"]
        outages.append(_safe_float(agg["outage_prob"],  "outage_prob",  arr))
        delays .append(_safe_float(agg["mean_delay_s"], "mean_delay_s", arr))
        p95s   .append(_safe_float(agg["p95_delay_s"],  "p95_delay_s",  arr))
        arrivals_list.append(arr)

        # RC1: unfinished fraction (non-zero only when deadline_drop=False)
        arr = agg["arrivals_post"]
        unf = agg["unfinished_post"]
        unfinished_fracs.append(unf / arr if arr > 0 else 0.0)

        all_delays.extend(agg["delays_post"])

        for fid, fs in res["per_flow"].items():
            f_arr = fs["arrivals_post"]
            per_flow_outage.setdefault(fid, []).append(
                _safe_float(fs["outage_prob"],  "outage_prob",  f_arr)
            )
            per_flow_delay.setdefault(fid, []).append(
                _safe_float(fs["mean_delay_s"], "mean_delay_s", f_arr)
            )

    def _mean(v): return float(np.mean(v))
    def _std(v):  return float(np.std(v, ddof=1)) if len(v) > 1 else 0.0

    return {
        "outage_mean"          : _mean(outages),
        "outage_std"           : _std(outages),
        "delay_mean"           : _mean(delays),
        "delay_std"            : _std(delays),
        "p95_mean"             : _mean(p95s),
        "p95_std"              : _std(p95s),
        "unfinished_frac_mean" : _mean(unfinished_fracs),   # RC1
        "unfinished_frac_std"  : _std(unfinished_fracs),    # RC1
        "per_flow_outage_mean" : {fid: _mean(v) for fid, v in per_flow_outage.items()},
        "per_flow_delay_mean"  : {fid: _mean(v) for fid, v in per_flow_delay.items()},
        "all_delays"           : all_delays,
        "all_arrivals_mean"    : _mean(arrivals_list),
    }


def _safe_float(value: float, field: str, arrivals: int) -> float:
    """
    Return value if finite.
    If NaN and arrivals==0: silently return 0.0 (no requests → no statistic).
    If NaN and arrivals>0 and field is outage_prob: warn — unexpected.
    If NaN and arrivals>0 and field is a delay metric: silently return 0.0 —
      this is expected when deadline_drop=True and no request was ever served
      (all dropped before completion → delays_post empty → NaN mean/p95).
    """
    if not np.isnan(value):
        return float(value)
    if arrivals == 0:
        return 0.0
    # Delay NaN with arrivals>0 is expected when all requests are dropped
    # (outage mode, heavy load): delays_post is empty → mean/p95 = NaN.
    # Only warn for outage_prob NaN, which is always computable when arrivals>0.
    if field == "outage_prob":
        warnings.warn(
            f"NaN in 'outage_prob' with arrivals_post={arrivals} — "
            "this may indicate a simulator bug. Treating as 0.0.",
            stacklevel=3,
        )
    return 0.0


def _plot_with_bands(ax, x, means, stds, style: dict, label_suffix: str = "") -> None:
    """Plot mean line + ±1 std shaded band."""
    means = np.array(means)
    stds  = np.array(stds)
    lbl   = style["label"] + label_suffix
    ax.plot(x, means, marker=style["marker"], color=style["color"],
            lw=style["lw"], ls=style["ls"], label=lbl)
    ax.fill_between(x, means - stds, means + stds,
                    color=style["color"], alpha=0.15)


def _rc1_annotation(ax, unf_fracs: list[float], lambdas) -> None:
    """
    RC1: annotate plot with unfinished fraction warning if material.
    Draws a small text box on the first λ where unfinished_frac > threshold.
    """
    for lam, frac in zip(lambdas, unf_fracs):
        if frac > UNFINISHED_WARN_FRAC:
            ax.axvline(lam, color="red", lw=0.8, ls=":", alpha=0.5)
            ax.text(lam, ax.get_ylim()[1] * 0.92,
                    f"unf>{UNFINISHED_WARN_FRAC:.0%}",
                    fontsize=7, color="red", rotation=90, va="top")
            break


def _save(fig, name: str) -> None:
    path = OUT_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {path.name}")


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"    Saved: {path.name}")


# =============================================================================
# Experiment A — Outage probability vs offered load
# =============================================================================

def run_experiment_A(cache: RateCache) -> None:
    """
    Outage probability vs λ for hybrid, dv_backbone, all_cv.
    Deadline drop ON.  5 seeds × 16 λ points × 3 architectures.
    """
    print("\n" + "=" * 60)
    print("Experiment A: Outage probability vs offered load")
    print("=" * 60)

    results: dict[str, dict] = {a: {} for a in ARCHITECTURES}

    for arch in ARCHITECTURES:
        print(f"\n  Architecture: {arch}")
        links = build_link_specs(arch, BACKBONE_KM_DEFAULT, ACCESS_KM_DEFAULT,
                                  buffer_cap_bits=BUFFER_CAP,
                                  cache=cache, verbose=False)
        for lam in LAMBDAS:
            flows = build_flow_specs(lam, **_flow_kwargs())
            r = _multi_seed_run(links, flows, SEEDS, enable_deadline_drop=True)
            results[arch][lam] = r
            print(f"    λ={lam:.3f}  outage={r['outage_mean']:.4f}±{r['outage_std']:.4f}")

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(7, 5))
    for arch in ARCHITECTURES:
        means = [results[arch][l]["outage_mean"] for l in LAMBDAS]
        stds  = [results[arch][l]["outage_std"]  for l in LAMBDAS]
        _plot_with_bands(ax, LAMBDAS, means, stds, ARCH_STYLE[arch])

    ax.set_xlabel("Offered load λ (requests/s)", fontsize=11)
    ax.set_ylabel("Outage probability", fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    ax.set_title("Outage probability vs offered load  (mean ± std, 5 seeds)", fontsize=11)
    fig.tight_layout()
    _save(fig, "exp_A_outage_vs_lambda.png")

    # --- CSV ---
    header = ["architecture", "lambda",
              "outage_mean", "outage_std",
              "arrivals_mean"]
    rows = []
    for arch in ARCHITECTURES:
        for lam in LAMBDAS:
            r = results[arch][lam]
            rows.append([arch, f"{lam:.4f}",
                         f"{r['outage_mean']:.6f}", f"{r['outage_std']:.6f}",
                         f"{r['all_arrivals_mean']:.1f}"])
    _write_csv(OUT_DIR / "exp_A_results.csv", header, rows)


# =============================================================================
# Experiment B — Mean + P95 delay vs offered load
# =============================================================================

def run_experiment_B(cache: RateCache) -> None:
    """
    Mean and P95 delay vs λ for all architectures (deadline_drop=OFF).
    Also plots per-flow mean delay for the hybrid architecture.

    RC1: unfinished_frac is printed and annotated on the plot.
    If unfinished_frac > 5 % at any λ, that λ is flagged in the plot
    and the CSV so reviewers can assess whether mean delay is meaningful.
    """
    print("\n" + "=" * 60)
    print("Experiment B: Mean delay vs offered load  [RC1: unfinished tracked]")
    print("=" * 60)

    results: dict[str, dict] = {a: {} for a in ARCHITECTURES}

    for arch in ARCHITECTURES:
        print(f"\n  Architecture: {arch}")
        links = build_link_specs(arch, BACKBONE_KM_DEFAULT, ACCESS_KM_DEFAULT,
                                  buffer_cap_bits=BUFFER_CAP,
                                  cache=cache, verbose=False)
        for lam in LAMBDAS:
            flows = build_flow_specs(lam, **_flow_kwargs())
            r = _multi_seed_run(links, flows, SEEDS, enable_deadline_drop=False)
            results[arch][lam] = r
            unf = r["unfinished_frac_mean"]
            flag = "  *** RC1: unfinished>{:.0%}".format(UNFINISHED_WARN_FRAC) \
                   if unf > UNFINISHED_WARN_FRAC else ""
            print(f"    λ={lam:.3f}  delay={r['delay_mean']:.1f}s  "
                  f"unf={unf:.3f}{flag}")

    # --- Plot B1: aggregate delay, 3 architectures ---
    fig1, ax1 = plt.subplots(figsize=(7, 5))
    for arch in ARCHITECTURES:
        means = [results[arch][l]["delay_mean"] for l in LAMBDAS]
        stds  = [results[arch][l]["delay_std"]  for l in LAMBDAS]
        unfs  = [results[arch][l]["unfinished_frac_mean"] for l in LAMBDAS]
        _plot_with_bands(ax1, LAMBDAS, means, stds, ARCH_STYLE[arch])
        if arch == "hybrid":
            _rc1_annotation(ax1, unfs, LAMBDAS)   # annotate overload boundary

    ax1.set_xlabel("Offered load λ (requests/s)", fontsize=11)
    ax1.set_ylabel("Mean buffering delay (s)", fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9)
    ax1.set_title("Mean buffering delay vs offered load  (mean ± std, 5 seeds)\n"
                  "Red dotted line = overload boundary (unfinished > 5 %)", fontsize=10)
    fig1.tight_layout()
    _save(fig1, "exp_B_delay_vs_lambda.png")

    # --- Plot B2: per-flow delay, hybrid only ---
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    for fid, col in zip([0, 1, 2], FLOW_COLORS):
        means = [results["hybrid"][l]["per_flow_delay_mean"].get(fid, float("nan"))
                 for l in LAMBDAS]
        ax2.plot(LAMBDAS, means, marker="o", color=col, lw=1.8,
                 label=f"Flow {fid}")

    ax2.set_xlabel("Offered load λ (requests/s)", fontsize=11)
    ax2.set_ylabel("Mean buffering delay (s)", fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=9)
    ax2.set_title("Per-flow mean delay vs offered load  [Hybrid architecture]", fontsize=11)
    fig2.tight_layout()
    _save(fig2, "exp_B_perflow_delay.png")

    # --- CSV ---
    header = ["architecture", "lambda",
              "delay_mean_s", "delay_std_s",
              "p95_mean_s",   "p95_std_s",
              "unfinished_frac_mean", "unfinished_frac_std",   # RC1
              "rc1_flag"]
    rows = []
    for arch in ARCHITECTURES:
        for lam in LAMBDAS:
            r = results[arch][lam]
            flag = "WARN" if r["unfinished_frac_mean"] > UNFINISHED_WARN_FRAC else "OK"
            rows.append([arch, f"{lam:.4f}",
                         f"{r['delay_mean']:.4f}",  f"{r['delay_std']:.4f}",
                         f"{r['p95_mean']:.4f}",    f"{r['p95_std']:.4f}",
                         f"{r['unfinished_frac_mean']:.4f}",
                         f"{r['unfinished_frac_std']:.4f}",
                         flag])
    _write_csv(OUT_DIR / "exp_B_results.csv", header, rows)


# =============================================================================
# Experiment C — Outage vs backbone distance
# =============================================================================

def run_experiment_C(cache: RateCache) -> None:
    """
    Outage vs backbone link distance for hybrid and dv_backbone.
    Fixed λ=0.5, access=10 km.  all_cv skipped (0 bps at all backbone_km).
    """
    print("\n" + "=" * 60)
    print("Experiment C: Outage vs backbone distance")
    print("=" * 60)

    archs = ["hybrid", "dv_backbone"]
    results: dict[str, dict] = {a: {} for a in archs}

    for arch in archs:
        print(f"\n  Architecture: {arch}")
        for bb_km in BACKBONE_KMS:
            links = build_link_specs(arch, bb_km, ACCESS_KM_DEFAULT,
                                      buffer_cap_bits=BUFFER_CAP,
                                      cache=cache, verbose=False)
            flows = build_flow_specs(lambda_total=0.5, **_flow_kwargs())
            r = _multi_seed_run(links, flows, SEEDS, enable_deadline_drop=True)
            results[arch][bb_km] = r
            bb_rate = next(lk.rate_bps for lk in links if lk.link_id == LINK_BB_0)
            print(f"    bb={bb_km:.0f}km  rate={bb_rate:.2e}bps  "
                  f"outage={r['outage_mean']:.4f}±{r['outage_std']:.4f}")

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(7, 5))
    for arch in archs:
        means = [results[arch][b]["outage_mean"] for b in BACKBONE_KMS]
        stds  = [results[arch][b]["outage_std"]  for b in BACKBONE_KMS]
        _plot_with_bands(ax, BACKBONE_KMS, means, stds, ARCH_STYLE[arch])

    ax.set_xlabel("Backbone link distance (km)", fontsize=11)
    ax.set_ylabel("Outage probability", fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    ax.set_title("Outage vs backbone distance  (λ=0.5, access=10 km, mean ± std)", fontsize=11)
    fig.tight_layout()
    _save(fig, "exp_C_outage_vs_backbone_km.png")

    # --- CSV ---
    header = ["architecture", "backbone_km",
              "backbone_rate_bps",
              "outage_mean", "outage_std"]
    rows = []
    for arch in archs:
        for bb_km in BACKBONE_KMS:
            links = build_link_specs(arch, bb_km, ACCESS_KM_DEFAULT,
                                      buffer_cap_bits=BUFFER_CAP,
                                      cache=cache, verbose=False)
            bb_rate = next(lk.rate_bps for lk in links if lk.link_id == LINK_BB_0)
            r = results[arch][bb_km]
            rows.append([arch, f"{bb_km:.1f}", f"{bb_rate:.4e}",
                         f"{r['outage_mean']:.6f}", f"{r['outage_std']:.6f}"])
    _write_csv(OUT_DIR / "exp_C_results.csv", header, rows)


# =============================================================================
# Experiment D — Access bottleneck sensitivity
# =============================================================================

def run_experiment_D(cache: RateCache) -> None:
    """
    Outage and access-link rate vs access distance (hybrid only).
    Fixed λ=0.5, backbone=100 km.

    Key cross-layer insight: outage spikes when access distance exceeds
    CV-MDI range (~30 km) even though the TF backbone is unaffected.
    """
    print("\n" + "=" * 60)
    print("Experiment D: Access bottleneck sensitivity  [cross-layer insight]")
    print("=" * 60)

    outage_means, outage_stds = [], []
    access_rates_bps          = []

    for acc_km in ACCESS_KMS:
        links = build_link_specs("hybrid", BACKBONE_KM_DEFAULT, acc_km,
                                  buffer_cap_bits=BUFFER_CAP,
                                  cache=cache, verbose=False)
        acc_rate = next(lk.rate_bps for lk in links if lk.link_id == LINK_ACCESS_0)
        access_rates_bps.append(acc_rate)

        flows = build_flow_specs(lambda_total=0.5, **_flow_kwargs())
        r = _multi_seed_run(links, flows, SEEDS, enable_deadline_drop=True)
        outage_means.append(r["outage_mean"])
        outage_stds .append(r["outage_std"])
        print(f"  acc={acc_km:.0f}km  acc_rate={acc_rate:.2e}bps  "
              f"outage={r['outage_mean']:.4f}±{r['outage_std']:.4f}")

    # --- Plot D1: outage vs access distance ---
    fig1, ax1 = plt.subplots(figsize=(7, 5))
    means = np.array(outage_means)
    stds  = np.array(outage_stds)
    ax1.plot(ACCESS_KMS, means, marker="o", color=ARCH_STYLE["hybrid"]["color"], lw=2)
    ax1.fill_between(ACCESS_KMS, means - stds, means + stds,
                     color=ARCH_STYLE["hybrid"]["color"], alpha=0.15)
    ax1.set_xlabel("Access link distance (km)", fontsize=11)
    ax1.set_ylabel("Outage probability", fontsize=11)
    ax1.set_ylim(0, 1.05)
    ax1.grid(True, alpha=0.3)
    ax1.set_title("Outage vs access distance  [Hybrid, λ=0.5, backbone=100 km]\n"
                  "Cross-layer insight: outage driven by CV-MDI access range limit",
                  fontsize=10)
    fig1.tight_layout()
    _save(fig1, "exp_D_access_bottleneck.png")

    # --- Plot D2: access rate vs distance (physical cause) ---
    fig2, ax2 = plt.subplots(figsize=(7, 4))
    nonzero_rates = [r if r > 0 else np.nan for r in access_rates_bps]
    ax2.semilogy(ACCESS_KMS, nonzero_rates,
                 marker="o", color=ARCH_STYLE["hybrid"]["color"], lw=2)
    ax2.set_xlabel("Access link distance (km)", fontsize=11)
    ax2.set_ylabel("CV-MDI access rate (bps, log scale)", fontsize=11)
    ax2.grid(True, alpha=0.3, which="both")
    ax2.set_title("CV-MDI access key rate vs distance  (η_d = 0.97)", fontsize=11)
    fig2.tight_layout()
    _save(fig2, "exp_D_access_rate.png")

    # --- CSV ---
    header = ["access_km", "access_rate_bps",
              "outage_mean", "outage_std"]
    rows = [[f"{a:.1f}", f"{r:.4e}", f"{om:.6f}", f"{os:.6f}"]
            for a, r, om, os in
            zip(ACCESS_KMS, access_rates_bps, outage_means, outage_stds)]
    _write_csv(OUT_DIR / "exp_D_results.csv", header, rows)


# =============================================================================
# Experiment E — Per-flow delay CDF and fairness
# =============================================================================

def run_experiment_E(cache: RateCache) -> None:
    """
    Per-flow delay ECDF at λ = 0.5 and 1.0 (hybrid, deadline_drop=OFF).

    RC1: unfinished_frac is printed per flow and saved to CSV.
    If unfinished_frac > 5 %, the ECDF only covers the *finished* fraction
    of requests and that is stated in the plot title.
    """
    print("\n" + "=" * 60)
    print("Experiment E: Per-flow delay CDF + fairness  [RC1: unfinished tracked]")
    print("=" * 60)

    links = build_link_specs("hybrid", BACKBONE_KM_DEFAULT, ACCESS_KM_DEFAULT,
                              buffer_cap_bits=BUFFER_CAP,
                              cache=cache, verbose=False)

    fairness_rows = []
    fairness_header = ["lambda", "flow_id",
                       "p50_s", "p95_s", "p99_s", "max_s",
                       "n_finished", "unfinished_frac", "rc1_flag"]

    for lam in LAMBDA_CDF:
        print(f"\n  λ = {lam}")
        flows = build_flow_specs(lam, **_flow_kwargs())

        # Collect per-flow delay lists across all seeds
        per_flow_delays: dict[int, list[float]] = {0: [], 1: [], 2: []}
        per_flow_unf   : dict[int, list[float]] = {0: [], 1: [], 2: []}

        for sd in SEEDS:
            sim = _make_sim(links, flows, enable_deadline_drop=False, seed=sd)
            res = sim.run(T_s=T_S, warmup_s=WARMUP_S)

            for fid in [0, 1, 2]:
                fs = res["per_flow"][fid]
                per_flow_delays[fid].extend(fs["delays_post"])
                # Bug 3 fix: exact per-flow unfinished_frac now in simulator output
                per_flow_unf[fid].append(
                    fs["unfinished_frac"] if not np.isnan(fs["unfinished_frac"]) else 0.0
                )

        # --- ECDF plot ---
        fig, ax = plt.subplots(figsize=(7, 5))

        for fid, col in zip([0, 1, 2], FLOW_COLORS):
            d = np.sort(per_flow_delays[fid])
            if len(d) == 0:
                continue
            ecdf_y = np.arange(1, len(d) + 1) / len(d)
            ax.step(d, ecdf_y, where="post", color=col, lw=1.8,
                    label=f"Flow {fid}  (n={len(d)})")

            # RC1: print percentiles + unfinished
            unf_mean = float(np.mean(per_flow_unf[fid]))
            p50  = float(np.percentile(d, 50))
            p95  = float(np.percentile(d, 95))
            p99  = float(np.percentile(d, 99))
            dmax = float(d[-1])
            flag = "WARN" if unf_mean > UNFINISHED_WARN_FRAC else "OK"
            print(f"    Flow {fid}: p50={p50:.1f}s  p95={p95:.1f}s  "
                  f"p99={p99:.1f}s  max={dmax:.1f}s  "
                  f"unf_frac={unf_mean:.3f}  [{flag}]")
            fairness_rows.append([
                f"{lam:.2f}", fid,
                f"{p50:.3f}", f"{p95:.3f}", f"{p99:.3f}", f"{dmax:.3f}",
                len(d), f"{unf_mean:.4f}", flag,
            ])

        # RC1: annotate if any flow is overloaded
        unf_fracs_all = [np.mean(per_flow_unf[fid]) for fid in [0, 1, 2]]
        max_unf = max(unf_fracs_all)
        unf_note = (f"\nRC1: max unfinished fraction = {max_unf:.1%} "
                    f"({'> threshold — ECDF covers finished only' if max_unf > UNFINISHED_WARN_FRAC else 'OK'}"
                    f")")

        ax.set_xlabel("End-to-end buffering delay (s)", fontsize=11)
        ax.set_ylabel("CDF", fontsize=11)
        ax.set_xlim(left=0)
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
        ax.set_title(f"Per-flow delay CDF  [Hybrid, λ={lam}]{unf_note}", fontsize=10)
        fig.tight_layout()
        lam_str = f"{lam}".replace(".", "p")
        _save(fig, f"exp_E_delay_cdf_lam{lam_str}.png")

    # --- Fairness CSV ---
    _write_csv(OUT_DIR / "exp_E_fairness.csv", fairness_header, fairness_rows)


# =============================================================================
# __main__
# =============================================================================

def _prewarm_cache(cache: RateCache) -> None:
    """
    Compute and cache all TF rates needed across experiments C and D
    before starting the main loops, so optimizer output doesn't interleave
    with per-λ progress prints.
    """
    needed_bb  = [(arch, bb, ACCESS_KM_DEFAULT)
                  for arch in ["hybrid", "dv_backbone"]
                  for bb in BACKBONE_KMS]
    needed_acc = [("hybrid", BACKBONE_KM_DEFAULT, acc)
                  for acc in ACCESS_KMS]

    all_needed = list({(arch, bb, acc)
                       for arch, bb, acc in needed_bb + needed_acc})

    print("\nPre-warming rate cache...")
    for arch, bb_km, acc_km in sorted(all_needed):
        build_link_specs(arch, bb_km, acc_km, buffer_cap_bits=BUFFER_CAP,
                         cache=cache, verbose=True)
    print(f"Cache now has {len(cache)} entries.\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run all experiments")
    parser.add_argument("--cache",      default="rate_cache.json")
    parser.add_argument("--outdir",     default=str(OUT_DIR),
                        help="Directory for all output files (created if missing)")
    parser.add_argument("--no-sanity",  action="store_true")
    parser.add_argument("--no-prewarm", action="store_true")
    parser.add_argument("--exp",        nargs="+",
                        choices=["A", "B", "C", "D", "E"],
                        default=["A", "B", "C", "D", "E"],
                        help="Which experiments to run (default: all)")
    args = parser.parse_args()

    # Wire output directory — create it if it doesn't exist
    OUT_DIR = Path(args.outdir).resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {OUT_DIR}")

    cache = RateCache(args.cache)
    print(f"RateCache: {args.cache}  ({len(cache)} entries loaded)")

    # --- Sanity checks ---
    if not args.no_sanity:
        for arch in ["hybrid", "dv_backbone"]:
            results = run_all_sanity_checks(arch,
                                             BACKBONE_KM_DEFAULT,
                                             ACCESS_KM_DEFAULT,
                                             cache=cache)
            if not all(results.values()):
                warnings.warn(
                    f"Sanity checks failed for '{arch}': {results}. "
                    "Experiments will still run — review warnings above.",
                    stacklevel=2,
                )

    # --- Pre-warm cache ---
    if not args.no_prewarm:
        _prewarm_cache(cache)

    # --- Run experiments ---
    exp_map = {
        "A": run_experiment_A,
        "B": run_experiment_B,
        "C": run_experiment_C,
        "D": run_experiment_D,
        "E": run_experiment_E,
    }
    for key in args.exp:
        exp_map[key](cache)

    # --- Summary ---
    print("\n" + "=" * 60)
    print("All experiments complete. Output files:")
    outputs = [
        "exp_A_outage_vs_lambda.png", "exp_A_results.csv",
        "exp_B_delay_vs_lambda.png", "exp_B_perflow_delay.png", "exp_B_results.csv",
        "exp_C_outage_vs_backbone_km.png", "exp_C_results.csv",
        "exp_D_access_bottleneck.png", "exp_D_access_rate.png", "exp_D_results.csv",
        "exp_E_delay_cdf_lam0p5.png", "exp_E_delay_cdf_lam1p0.png", "exp_E_fairness.csv",
    ]
    for f in outputs:
        p = OUT_DIR / f
        status = "✓" if p.exists() else "✗ missing"
        print(f"  {status}  {f}")
    print("=" * 60)
