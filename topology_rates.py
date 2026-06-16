"""
topology_rates.py  —  Part 2

Topology definition, physical-layer rate computation, JSON rate cache,
and sanity checks for the hybrid QKD network study.

Sits between the physics models (qkd_final_v2.py, four_phase_tf_qkd_corrected.py)
and the simulator (hybrid_simulator.py). Part 3 (experiments.py) imports only
the two public functions: build_link_specs() and build_flow_specs().

Design decisions (all verified against the physics models before coding)
------------------------------------------------------------------------
D1  CV-MDI rate is exactly 0.0 bps at 100 km (model terminates ~30 km).
    "all_cv" backbone is therefore a trivially dead baseline. It is kept
    as a feasibility floor but dv_backbone is the primary comparison.

D2  Cache stores SKR (bit/pulse), not bps. pulse_rate is applied at
    retrieval time. Cache key is (protocol, distance_km, scenario, Ntot,
    trials, refine_steps) so any change to optimizer settings invalidates
    old entries correctly.

D3  All three production flows cross link 3 (bb_1). The bottleneck sanity
    check therefore uses a temporary 4th control flow whose path bypasses
    link 3 entirely, making the comparison meaningful.

D4  Sanity checks warn-and-report, never hard-assert. A failed sanity
    check prints a clear WARNING and returns False; __main__ collects all
    results and prints a summary table. Experiments can still run.

Network topology (7 links, 3 flows, no routing)
------------------------------------------------
Link IDs
    0  access_0   CV-MDI  User_A  — G1
    1  access_1   CV-MDI  User_B  — G2
    2  bb_0       TF      G1      — G2
    3  bb_1       TF      G2      — G3   ← bottleneck (all flows cross it)
    4  bb_2       TF      G3      — G4
    5  access_3   CV-MDI  G4      — User_D
    6  access_2   CV-MDI  G3      — User_C

Flow paths
    Flow 0  User_A → User_D   [0, 2, 3, 4, 5]  (full backbone)
    Flow 1  User_B → User_D   [1, 3, 4, 5]     (shares bb_1, bb_2)
    Flow 2  User_A → User_C   [0, 2, 3, 6]     (shares bb_0, bb_1)
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Literal

import numpy as np

# --- project imports ---
sys.path.insert(0, str(Path(__file__).parent))
from hybrid_simulator import FlowSpec, HybridNetworkSimulator, LinkSpec

# Physics models are expected to live in the same directory as this file.
# We insert that directory (resolved to an absolute path to avoid ambiguity)
# rather than navigating with ".." which points to the wrong place when all
# files share a single folder (verified: parent/.. resolves to /home, not
# /home/claude, so the import would silently fail).
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

try:
    from qkd_final_v2 import CV_MDI_QKD_System, DV_MDI_QKD_System
    from four_phase_tf_qkd_corrected import FourPhaseTFQKD
except ImportError as e:
    raise ImportError(
        "Cannot find physics models (qkd_final_v2.py, "
        "four_phase_tf_qkd_corrected.py). "
        f"Expected them in: {_HERE}"
    ) from e


# =============================================================================
# Constants
# =============================================================================

# Default pulse rate for bps conversion
DEFAULT_PULSE_RATE_HZ: float = 1e9

# Default TF optimizer settings
TF_TRIALS       : int = 300
TF_REFINE_STEPS : int = 3
TF_NTOT         : float = 3.2e14
TF_SCENARIO     : str = "ULL"

# Cache model version — bump this string whenever TF physics code or
# eta_d defaults change so old cache entries are automatically invalidated.
TF_MODEL_VERSION: str = "tf_four_phase_v1"

# Architecture names
Architecture = Literal["hybrid", "dv_backbone", "all_cv"]

# Topology constants
N_BACKBONE_LINKS : int = 3   # bb_0, bb_1, bb_2
N_ACCESS_LINKS   : int = 4   # access_0, access_1, access_2, access_3
N_LINKS_TOTAL    : int = 7

# Link ID assignments (fixed — do not change without updating build_link_specs)
LINK_ACCESS_0 = 0   # User_A — G1  (CV-MDI)
LINK_ACCESS_1 = 1   # User_B — G2  (CV-MDI)
LINK_BB_0     = 2   # G1     — G2  (backbone)
LINK_BB_1     = 3   # G2     — G3  (backbone, bottleneck)
LINK_BB_2     = 4   # G3     — G4  (backbone)
LINK_ACCESS_3 = 5   # G4     — User_D  (CV-MDI)
LINK_ACCESS_2 = 6   # G3     — User_C  (CV-MDI)

BACKBONE_LINK_IDS = [LINK_BB_0, LINK_BB_1, LINK_BB_2]
ACCESS_LINK_IDS   = [LINK_ACCESS_0, LINK_ACCESS_1, LINK_ACCESS_2, LINK_ACCESS_3]
BOTTLENECK_LINK_ID = LINK_BB_1   # shared by all 3 flows


# =============================================================================
# Rate cache
# =============================================================================

class RateCache:
    """
    JSON-backed cache mapping (protocol, distance_km, scenario, Ntot,
    trials, refine_steps) → SKR in bit/pulse.

    Stores SKR (protocol-level metric), not bps, so that changing
    pulse_rate never requires recomputation (D2).

    Thread-safety: single-process only (fine for this use case).
    """

    def __init__(self, path: str | Path = "rate_cache.json") -> None:
        self._path = Path(path)
        self._data: dict[str, float] = {}
        self._load()

    # ------------------------------------------------------------------
    def _load(self) -> None:
        if self._path.exists():
            try:
                self._data = json.loads(self._path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                print(f"[RateCache] WARNING: could not read {self._path}, starting fresh.")
                self._data = {}

    def _save(self) -> None:
        try:
            self._path.write_text(
                json.dumps(self._data, indent=2, sort_keys=True),
                encoding="utf-8",
            )
        except OSError as e:
            print(f"[RateCache] WARNING: could not save cache: {e}")

    # ------------------------------------------------------------------
    @staticmethod
    def _key(protocol: str, distance_km: float,
             scenario: str, Ntot: float,
             trials: int, refine_steps: int,
             model_version: str = TF_MODEL_VERSION) -> str:
        """
        Cache key includes all parameters that affect the computed SKR.
        - distance_km rounded to 4 decimal places to avoid float noise.
        - model_version allows forced invalidation when physics code changes.
        """
        return json.dumps(
            [protocol, round(distance_km, 4), scenario, Ntot,
             trials, refine_steps, model_version],
            separators=(",", ":"),
        )

    # ------------------------------------------------------------------
    def get(self, protocol: str, distance_km: float,
            scenario: str = TF_SCENARIO, Ntot: float = TF_NTOT,
            trials: int = TF_TRIALS, refine_steps: int = TF_REFINE_STEPS,
            model_version: str = TF_MODEL_VERSION,
            ) -> float | None:
        return self._data.get(
            self._key(protocol, distance_km, scenario, Ntot,
                      trials, refine_steps, model_version)
        )

    def set(self, skr: float,
            protocol: str, distance_km: float,
            scenario: str = TF_SCENARIO, Ntot: float = TF_NTOT,
            trials: int = TF_TRIALS, refine_steps: int = TF_REFINE_STEPS,
            model_version: str = TF_MODEL_VERSION,
            ) -> None:
        self._data[
            self._key(protocol, distance_km, scenario, Ntot,
                      trials, refine_steps, model_version)
        ] = float(skr)
        self._save()

    def __len__(self) -> int:
        return len(self._data)


# =============================================================================
# Physical-layer rate functions (SKR in bit/pulse)
# =============================================================================

def _cv_mdi_skr(distance_km: float, eta_d: float = 0.97) -> float:
    """CV-MDI secret key rate in bit/pulse. Returns 0.0 beyond ~30 km."""
    return float(CV_MDI_QKD_System(eta_d=eta_d).calculate_rate(distance_km))


def _dv_mdi_skr(distance_km: float, eta_d: float = 0.66) -> float:
    """DV-MDI secret key rate in bit/pulse."""
    return float(DV_MDI_QKD_System(eta_d=eta_d).calculate_rate(distance_km))


def _tf_skr(distance_km: float,
             scenario: str = TF_SCENARIO,
             Ntot: float = TF_NTOT,
             trials: int = TF_TRIALS,
             refine_steps: int = TF_REFINE_STEPS,
             cache: RateCache | None = None,
             verbose: bool = True) -> float:
    """
    Four-phase TF-QKD secret key rate in bit/pulse.
    Uses cache if provided; falls back to optimizer otherwise.
    """
    if cache is not None:
        cached = cache.get("tf", distance_km, scenario, Ntot, trials, refine_steps,
                           TF_MODEL_VERSION)
        if cached is not None:
            return cached

    if verbose:
        print(f"  [TF optimizer] running for {distance_km:.1f} km "
              f"(trials={trials}, refine={refine_steps}) ...", end=" ", flush=True)
    t0 = time.time()
    tf = FourPhaseTFQKD(scenario=scenario, Ntot=Ntot)
    best_skr, _ = tf.optimize(L_km_total=distance_km,
                               trials=trials, refine_steps=refine_steps)
    elapsed = time.time() - t0
    if verbose:
        print(f"done in {elapsed:.1f}s  SKR={best_skr:.3e} bit/pulse")

    if cache is not None:
        cache.set(best_skr, "tf", distance_km, scenario, Ntot, trials, refine_steps,
                  TF_MODEL_VERSION)

    return float(best_skr)


# =============================================================================
# Core public function 1: build_link_specs
# =============================================================================

def build_link_specs(
    architecture   : Architecture,
    backbone_km    : float = 100.0,
    access_km      : float = 10.0,
    buffer_cap_bits: float = 1e9,
    pulse_rate_hz  : float = DEFAULT_PULSE_RATE_HZ,
    cache          : RateCache | None = None,
    verbose        : bool = True,
) -> list[LinkSpec]:
    """
    Build the full 7-link LinkSpec list for the hybrid QKD topology.

    Parameters
    ----------
    architecture    : "hybrid"      — CV-MDI access + TF backbone  (proposed)
                      "dv_backbone" — CV-MDI access + DV-MDI backbone  (primary baseline)
                      "all_cv"      — CV-MDI everywhere  (feasibility floor, 0 bps at 100km)
    backbone_km     : distance of each backbone link (km)
    access_km       : distance of each access link (km)
    buffer_cap_bits : key buffer capacity per link (bits)
    pulse_rate_hz   : clock rate for converting bit/pulse → bps
    cache           : RateCache instance (recommended — TF optimizer is slow)
    verbose         : print progress for TF optimizer calls

    Returns
    -------
    list of 7 LinkSpec objects with link_ids 0–6 (see module docstring)
    """
    if backbone_km <= 0 or access_km <= 0:
        raise ValueError("backbone_km and access_km must be > 0")
    if pulse_rate_hz <= 0:
        raise ValueError("pulse_rate_hz must be > 0")

    # --- compute rates ---
    acc_skr = _cv_mdi_skr(access_km)
    acc_bps = acc_skr * pulse_rate_hz

    # D1: warn explicitly if access rate is zero (CV-MDI range exceeded)
    if acc_bps == 0.0:
        print(f"  [WARNING] CV-MDI access rate is 0 at {access_km:.1f} km "
              f"(model range ~30 km). All flows will starve.")

    if architecture == "hybrid":
        bb_skr = _tf_skr(backbone_km, cache=cache, verbose=verbose)
        bb_bps = bb_skr * pulse_rate_hz
        bb_protocol: Literal["cv_mdi", "tf", "dv_mdi"] = "tf"

    elif architecture == "dv_backbone":
        bb_skr = _dv_mdi_skr(backbone_km)
        bb_bps = bb_skr * pulse_rate_hz
        bb_protocol = "dv_mdi"
        if bb_bps == 0.0:
            print(f"  [WARNING] DV-MDI backbone rate is 0 at {backbone_km:.1f} km.")

    elif architecture == "all_cv":
        # D1: CV-MDI backbone rate is 0 beyond ~30km — explicitly labelled
        bb_skr = _cv_mdi_skr(backbone_km)
        bb_bps = bb_skr * pulse_rate_hz
        bb_protocol = "cv_mdi"
        if bb_bps == 0.0:
            print(f"  [WARNING] CV-MDI backbone rate is 0 at {backbone_km:.1f} km "
                  f"(expected: model terminates ~30 km). 'all_cv' is the feasibility floor.")

    else:
        raise ValueError(f"Unknown architecture '{architecture}'. "
                         f"Choose from: hybrid, dv_backbone, all_cv")

    # --- assemble LinkSpec list (IDs fixed per topology) ---
    return [
        LinkSpec(link_id=LINK_ACCESS_0, protocol="cv_mdi",  rate_bps=acc_bps,
                 buffer_cap_bits=buffer_cap_bits, distance_km=access_km),
        LinkSpec(link_id=LINK_ACCESS_1, protocol="cv_mdi",  rate_bps=acc_bps,
                 buffer_cap_bits=buffer_cap_bits, distance_km=access_km),
        LinkSpec(link_id=LINK_BB_0,     protocol=bb_protocol, rate_bps=bb_bps,
                 buffer_cap_bits=buffer_cap_bits, distance_km=backbone_km),
        LinkSpec(link_id=LINK_BB_1,     protocol=bb_protocol, rate_bps=bb_bps,
                 buffer_cap_bits=buffer_cap_bits, distance_km=backbone_km),
        LinkSpec(link_id=LINK_BB_2,     protocol=bb_protocol, rate_bps=bb_bps,
                 buffer_cap_bits=buffer_cap_bits, distance_km=backbone_km),
        LinkSpec(link_id=LINK_ACCESS_3, protocol="cv_mdi",  rate_bps=acc_bps,
                 buffer_cap_bits=buffer_cap_bits, distance_km=access_km),
        LinkSpec(link_id=LINK_ACCESS_2, protocol="cv_mdi",  rate_bps=acc_bps,
                 buffer_cap_bits=buffer_cap_bits, distance_km=access_km),
    ]


# =============================================================================
# Core public function 2: build_flow_specs
# =============================================================================

def build_flow_specs(
    lambda_total: float,
    small_bits  : float = 1e6,
    large_bits  : float = 10e6,
    p_large     : float = 0.20,
) -> list[FlowSpec]:
    """
    Build the 3 production flow specs, splitting lambda_total equally.

    Parameters
    ----------
    lambda_total : total offered load in requests/second (split equally)
    small_bits   : small request size in bits
    large_bits   : large request size in bits
    p_large      : probability of a large request

    Returns
    -------
    list of 3 FlowSpec objects with fixed paths through the 7-link topology
    """
    if lambda_total < 0:
        raise ValueError("lambda_total must be >= 0")
    lam_f = lambda_total / 3.0

    return [
        FlowSpec(flow_id=0, lambda_f=lam_f,
                 path_link_ids=[LINK_ACCESS_0, LINK_BB_0, LINK_BB_1, LINK_BB_2, LINK_ACCESS_3],
                 small_bits=small_bits, large_bits=large_bits, p_large=p_large),
        FlowSpec(flow_id=1, lambda_f=lam_f,
                 path_link_ids=[LINK_ACCESS_1, LINK_BB_1, LINK_BB_2, LINK_ACCESS_3],
                 small_bits=small_bits, large_bits=large_bits, p_large=p_large),
        FlowSpec(flow_id=2, lambda_f=lam_f,
                 path_link_ids=[LINK_ACCESS_0, LINK_BB_0, LINK_BB_1, LINK_ACCESS_2],
                 small_bits=small_bits, large_bits=large_bits, p_large=p_large),
    ]


# =============================================================================
# Sanity checks (warn-and-report, never hard-assert — D4)
# =============================================================================

def _run_sanity_sim(links: list[LinkSpec], flows: list[FlowSpec],
                    T_s: int = 10000, warmup_s: int = 1000,
                    deadline_s: float = 2000.0, seed: int = 42) -> dict:
    """Helper: run one sim and return aggregate stats."""
    sim = HybridNetworkSimulator(
        links=links, flows=flows,
        dt_s=1.0, deadline_s=deadline_s,
        enable_deadline_drop=True, seed=seed,
    )
    return sim.run(T_s=T_s, warmup_s=warmup_s)["aggregate"]


def sanity_lambda_zero(
    links: list[LinkSpec],
    lambda_near_zero: float = 0.001,
    outage_warn_threshold: float = 0.05,
    delay_warn_threshold_s: float = 10.0,
) -> bool:
    """
    At near-zero load the network should be almost idle:
    outage ≈ 0 and mean delay close to the simulation time-slot (dt=1.0s).

    Thresholds are absolute values in seconds/probability. The defaults
    (outage<0.05, delay<10s) are appropriate for dt=1.0s and request
    sizes of 1 Mbit. If you change dt or request sizes, pass explicit
    threshold values to this function rather than relying on the defaults.

    Returns True if all checks pass, False with WARNING otherwise.
    """
    print("  [sanity_lambda_zero]", end=" ")
    flows = build_flow_specs(lambda_total=lambda_near_zero)
    agg = _run_sanity_sim(links, flows)
    outage = agg["outage_prob"]
    delay  = agg["mean_delay_s"]

    ok_outage = (not math.isnan(outage)) and outage < outage_warn_threshold
    ok_delay  = (not math.isnan(delay))  and delay  < delay_warn_threshold_s

    status = "PASS" if (ok_outage and ok_delay) else "WARN"
    print(f"outage={outage:.4f} (thr<{outage_warn_threshold})  "
          f"delay={delay:.2f}s (thr<{delay_warn_threshold_s}s)  [{status}]")
    if status == "WARN":
        print("    WARNING: near-zero load produced unexpected outage/delay. "
              "Check link rates — CV-MDI or DV-MDI may be 0 at this distance.")
    return ok_outage and ok_delay


def sanity_buffer_monotone(
    architecture: Architecture = "hybrid",
    backbone_km : float = 100.0,
    access_km   : float = 10.0,
    lambda_total: float = 0.5,
    cache       : RateCache | None = None,
) -> bool:
    """
    Increasing buffer capacity must weakly decrease outage probability.

    Sweeps buffer caps [1e7, 1e8, 1e9, 1e10] at fixed load.
    Checks that outage is non-increasing (allows ties from floor=0).

    Returns True if monotone, False with WARNING otherwise.
    """
    print("  [sanity_buffer_monotone]", end=" ")
    caps = [1e7, 1e8, 1e9, 1e10]
    outages = []
    flows = build_flow_specs(lambda_total=lambda_total)
    for cap in caps:
        links = build_link_specs(architecture, backbone_km, access_km,
                                  buffer_cap_bits=cap, cache=cache, verbose=False)
        agg = _run_sanity_sim(links, flows)
        outages.append(agg["outage_prob"])

    pairs = list(zip(caps, outages))
    monotone = all(outages[i] >= outages[i + 1] - 1e-4
                   for i in range(len(outages) - 1))
    status = "PASS" if monotone else "WARN"
    vals = "  ".join(f"cap={c:.0e}→out={o:.4f}" for c, o in pairs)
    print(f"{vals}  [{status}]")
    if not monotone:
        print("    WARNING: outage did not decrease monotonically with buffer. "
              "Check for simulation noise — try more seeds.")
    return monotone


def sanity_bottleneck(
    architecture: Architecture = "hybrid",
    backbone_km : float = 100.0,
    access_km   : float = 10.0,
    lambda_total: float = 1.0,
    cache       : RateCache | None = None,
) -> bool:
    """
    A flow that crosses the bottleneck link (bb_1) must have higher outage
    than an equivalent control flow that bypasses it.

    D3: All 3 production flows cross bb_1, so this test uses a temporary
    two-flow setup:
      - stressed flow  crosses bb_1  (path [bb_0, bb_1])
      - control flow   bypasses bb_1 (path [bb_0] only)
    Both share bb_0 so the only difference is bb_1 on the stressed path.
    bb_1 gets 10× lower rate to make the bottleneck clearly visible.

    Returns True if stressed outage > control outage, False with WARNING.
    """
    print("  [sanity_bottleneck]", end=" ")

    # Build links using base architecture rates
    base_links = build_link_specs(architecture, backbone_km, access_km,
                                   cache=cache, verbose=False)

    # FIX 3: read each link's own rate — bb_0 and bb_1 may differ
    # if backbone distances are ever made heterogeneous
    bb0_rate = next(lk.rate_bps for lk in base_links if lk.link_id == LINK_BB_0)
    bb1_rate = next(lk.rate_bps for lk in base_links if lk.link_id == LINK_BB_1)
    bb0_proto = next(lk.protocol for lk in base_links if lk.link_id == LINK_BB_0)
    bb1_proto = next(lk.protocol for lk in base_links if lk.link_id == LINK_BB_1)

    links_bt = [
        LinkSpec(link_id=LINK_BB_0, protocol=bb0_proto,
                 rate_bps=bb0_rate,          # bb_0 keeps its own rate
                 buffer_cap_bits=1e9, distance_km=backbone_km),
        LinkSpec(link_id=LINK_BB_1, protocol=bb1_proto,
                 rate_bps=bb1_rate / 10.0,   # bb_1 is the bottleneck: 10× slower
                 buffer_cap_bits=1e9, distance_km=backbone_km),
    ]

    lam_f = lambda_total / 2.0
    # stressed flow  — must traverse both bb_0 AND bb_1
    # control flow   — only traverses bb_0 (bypasses bb_1)
    flows_bt = [
        FlowSpec(flow_id=10, lambda_f=lam_f, path_link_ids=[LINK_BB_0, LINK_BB_1],
                 small_bits=1e6, large_bits=1e6, p_large=0.0),
        FlowSpec(flow_id=11, lambda_f=lam_f, path_link_ids=[LINK_BB_0],
                 small_bits=1e6, large_bits=1e6, p_large=0.0),
    ]

    res = HybridNetworkSimulator(
        links=links_bt, flows=flows_bt,
        dt_s=1.0, deadline_s=500.0,
        enable_deadline_drop=True, seed=42,
    ).run(T_s=10000, warmup_s=1000)

    out_stressed = res["per_flow"][10]["outage_prob"]
    out_control  = res["per_flow"][11]["outage_prob"]
    ok = out_stressed > out_control
    status = "PASS" if ok else "WARN"
    print(f"stressed(crosses bb_1)={out_stressed:.4f}  "
          f"control(bypasses bb_1)={out_control:.4f}  [{status}]")
    if not ok:
        print("    WARNING: bottleneck flow did not show higher outage. "
              "Check rate ratio or increase lambda_total.")
    return ok


def run_all_sanity_checks(
    architecture: Architecture = "hybrid",
    backbone_km : float = 100.0,
    access_km   : float = 10.0,
    cache       : RateCache | None = None,
) -> dict[str, bool]:
    """
    Run all three sanity checks and return a results dict.
    Prints a summary table. Does not raise on failure (D4).
    """
    print("\n" + "─" * 60)
    print(f"Sanity checks  [{architecture}  bb={backbone_km}km  acc={access_km}km]")
    print("─" * 60)
    links = build_link_specs(architecture, backbone_km, access_km,
                              cache=cache, verbose=False)
    results = {
        "lambda_zero"  : sanity_lambda_zero(links),
        "buf_monotone" : sanity_buffer_monotone(architecture, backbone_km,
                                                 access_km, cache=cache),
        "bottleneck"   : sanity_bottleneck(architecture, backbone_km,
                                            access_km, cache=cache),
    }
    print("─" * 60)
    all_pass = all(results.values())
    summary = "ALL PASS ✓" if all_pass else "SOME WARNINGS — review above"
    print(f"Result: {summary}")
    print("─" * 60)
    return results


# =============================================================================
# __main__: print rate table + run sanity checks
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="topology_rates.py self-check")
    parser.add_argument("--backbone-km", type=float, default=100.0)
    parser.add_argument("--access-km",   type=float, default=10.0)
    parser.add_argument("--cache",       type=str,   default="rate_cache.json")
    parser.add_argument("--no-sanity",   action="store_true",
                        help="skip sanity checks (faster)")
    args = parser.parse_args()

    cache = RateCache(args.cache)
    print(f"RateCache: {args.cache}  ({len(cache)} entries loaded)")

    # ---- Rate table ----
    print("\n" + "=" * 70)
    print(f"Per-link rates  [backbone={args.backbone_km}km  access={args.access_km}km]")
    print("=" * 70)
    print(f"{'Architecture':<16} {'Link type':<14} {'Distance':>10} {'SKR (b/p)':>14} {'Rate (bps)':>14}")
    print("-" * 70)

    for arch in ("hybrid", "dv_backbone", "all_cv"):
        links = build_link_specs(arch, args.backbone_km, args.access_km,
                                  cache=cache, verbose=True)
        acc_link = next(lk for lk in links if lk.link_id == LINK_ACCESS_0)
        bb_link  = next(lk for lk in links if lk.link_id == LINK_BB_0)
        acc_skr = acc_link.rate_bps / DEFAULT_PULSE_RATE_HZ
        bb_skr  = bb_link.rate_bps  / DEFAULT_PULSE_RATE_HZ
        print(f"  {arch:<14}  access (CV-MDI)  {args.access_km:>8.1f}km  "
              f"{acc_skr:>14.3e}  {acc_link.rate_bps:>14.3e}")
        print(f"  {arch:<14}  backbone        {args.backbone_km:>8.1f}km  "
              f"{bb_skr:>14.3e}  {bb_link.rate_bps:>14.3e}")
    print("=" * 70)

    # ---- Flow spec preview ----
    print("\nFlow specs (lambda_total=1.0 → each flow λ=0.333/s):")
    for fl in build_flow_specs(1.0):
        print(f"  Flow {fl.flow_id}: λ={fl.lambda_f:.4f}  path={fl.path_link_ids}")

    # ---- Sanity checks ----
    if not args.no_sanity:
        for arch in ("hybrid", "dv_backbone"):
            run_all_sanity_checks(arch, args.backbone_km, args.access_km, cache=cache)
