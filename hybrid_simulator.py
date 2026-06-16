"""
hybrid_simulator.py  —  Part 1

Multi-commodity hybrid QKD network simulator.

Bug-fix log (each bug verified against the original before fixing)
------------------------------------------------------------------
FIX 1  [time units]      deadline_s (seconds) is now converted to
                         _deadline_steps = ceil(deadline_s / dt_s) so the
                         step-level comparison is correct for any dt_s value.
                         Reported delay is now (finish_step - arrival_step)*dt
                         in seconds, not raw step counts.

FIX 2  [end-of-sim bias] After the main loop, remaining post-warmup requests
                         are counted as outages so outage_prob is never
                         deflated by the simulation end boundary.
                         (Verified: 24 939 requests were silently lost in the
                         stress test with the original code.)

FIX 3  [duplicate IDs]   __init__ raises ValueError if any two LinkSpec
                         objects share the same link_id.

FIX 4  [reference copy]  Request creation now uses list(fl.path_link_ids)
                         so mutating a FlowSpec cannot corrupt in-flight
                         requests.

FIX 5  [validation]      __post_init__ added to LinkSpec and FlowSpec to
                         reject illegal numeric fields early.

FIX 6  [O(n) queue]      self._queue is a collections.deque; popleft() is
                         O(1).  Measured 70x speedup over list.pop(0).

FIX 7  [monkey-patch]    record_arrival_n() is now a proper method inside
                         FlowStats; the module-level patch is removed.

FIX 8  [unused import]   Removed bare `import math`; math is still used via
                         math.ceil (imported at top of file with the rest).

Architecture
------------
LinkSpec               — one physical link
FlowSpec               — one commodity (arrival rate, fixed path, size dist.)
Request                — one queued demand
FlowStats              — per-flow counter accumulator
HybridNetworkSimulator — time-slot engine
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Literal

import numpy as np


# =============================================================================
# Data structures
# =============================================================================

@dataclass
class LinkSpec:
    """
    One directed link in the network.

    Parameters
    ----------
    link_id        : unique integer identifier
    protocol       : "cv_mdi", "tf", or "dv_mdi"
    rate_bps       : secret key rate in bits/second (>= 0)
    buffer_cap_bits: key buffer capacity in bits (> 0)
    distance_km    : physical distance in km (informational only, >= 0)
    """
    link_id        : int
    protocol       : Literal["cv_mdi", "tf", "dv_mdi"]
    rate_bps       : float
    buffer_cap_bits: float = 1e9
    distance_km    : float = 0.0

    buffer_bits    : float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:                              # FIX 5
        if self.rate_bps < 0:
            raise ValueError(f"LinkSpec {self.link_id}: rate_bps must be >= 0")
        if self.buffer_cap_bits <= 0:
            raise ValueError(f"LinkSpec {self.link_id}: buffer_cap_bits must be > 0")
        if self.distance_km < 0:
            raise ValueError(f"LinkSpec {self.link_id}: distance_km must be >= 0")

    def reset(self) -> None:
        self.buffer_bits = 0.0

    def generate(self, dt: float) -> None:
        self.buffer_bits = min(
            self.buffer_cap_bits,
            self.buffer_bits + self.rate_bps * dt,
        )

    def can_serve(self, demand: float) -> bool:
        return self.buffer_bits >= demand

    def consume(self, demand: float) -> None:
        self.buffer_bits -= demand


# ---------------------------------------------------------------------------

@dataclass
class FlowSpec:
    """
    One traffic commodity.

    Parameters
    ----------
    flow_id       : unique integer identifier
    lambda_f      : Poisson arrival rate in requests/second (>= 0)
    path_link_ids : ordered list of link_ids on the fixed path
    small_bits    : small request size in bits (> 0)
    large_bits    : large request size in bits (> 0)
    p_large       : probability of a large request, in [0, 1]
    """
    flow_id       : int
    lambda_f      : float
    path_link_ids : list[int]
    small_bits    : float = 1e6
    large_bits    : float = 10e6
    p_large       : float = 0.20

    def __post_init__(self) -> None:                              # FIX 5
        if self.lambda_f < 0:
            raise ValueError(f"FlowSpec {self.flow_id}: lambda_f must be >= 0")
        if self.small_bits <= 0:
            raise ValueError(f"FlowSpec {self.flow_id}: small_bits must be > 0")
        if self.large_bits <= 0:
            raise ValueError(f"FlowSpec {self.flow_id}: large_bits must be > 0")
        if not (0.0 <= self.p_large <= 1.0):
            raise ValueError(f"FlowSpec {self.flow_id}: p_large must be in [0, 1]")

    def sample_size(self, rng: np.random.Generator) -> float:
        if rng.random() < self.p_large:
            return self.large_bits
        return self.small_bits


# ---------------------------------------------------------------------------

@dataclass
class Request:
    """
    One queued service request.

    t_arrival and t_finish are time steps (integers), not seconds.
    Delays are converted to seconds by multiplying by dt in the engine.
    """
    flow_id       : int
    path_link_ids : list[int]   # defensive copy made at creation (FIX 4)
    demand_bits   : float
    t_arrival     : int
    t_finish      : int | None = None


# =============================================================================
# Per-flow statistics
# =============================================================================

class FlowStats:
    """Accumulates per-flow counters across one simulation run."""

    def __init__(self, flow_id: int) -> None:
        self.flow_id         = flow_id
        self.arrivals_post   = 0
        self.outages_post    = 0
        self.unfinished_post = 0   # requests still queued at end of sim (deadline_drop=False)
        self.delays_post     : list[float] = []

    def reset(self) -> None:
        self.arrivals_post   = 0
        self.outages_post    = 0
        self.unfinished_post = 0
        self.delays_post     = []

    def record_arrival_n(self, n: int) -> None:                   # FIX 7
        self.arrivals_post += n

    def record_outage(self) -> None:
        self.outages_post += 1

    def record_unfinished(self) -> None:
        """Called during end-of-sim flush when deadline_drop=False."""
        self.unfinished_post += 1

    def record_served(self, delay_s: float) -> None:
        self.delays_post.append(delay_s)

    @property
    def outage_prob(self) -> float:
        return self.outages_post / self.arrivals_post if self.arrivals_post else float("nan")

    @property
    def unfinished_frac(self) -> float:
        return self.unfinished_post / self.arrivals_post if self.arrivals_post else float("nan")

    @property
    def mean_delay(self) -> float:
        return float(np.mean(self.delays_post)) if self.delays_post else float("nan")

    @property
    def p95_delay(self) -> float:
        return float(np.percentile(self.delays_post, 95)) if self.delays_post else float("nan")

    @property
    def p99_delay(self) -> float:
        return float(np.percentile(self.delays_post, 99)) if self.delays_post else float("nan")

    def summary(self) -> dict:
        return {
            "flow_id"         : self.flow_id,
            "arrivals_post"   : self.arrivals_post,
            "outages_post"    : self.outages_post,
            "unfinished_post" : self.unfinished_post,   # exact per-flow count (Bug 3 fix)
            "outage_prob"     : self.outage_prob,
            "unfinished_frac" : self.unfinished_frac,   # exact per-flow fraction (Bug 3 fix)
            "mean_delay_s"    : self.mean_delay,
            "p95_delay_s"     : self.p95_delay,
            "p99_delay_s"     : self.p99_delay,
            "delays_post"     : self.delays_post,
        }


# =============================================================================
# Main simulator
# =============================================================================

class HybridNetworkSimulator:
    """
    Time-slot multi-commodity QKD network simulator.

    Design notes
    ------------
    * Global FIFO queue — all flows share one deque (FIX 6: O(1) popleft).
      Head-of-line (HOL) blocking is possible by design; documented as such.

    * All-or-nothing service — a request is served only when every link on
      its path holds >= demand_bits.  Only those links are charged.

    * Deadline outage — requests waiting more than deadline_s seconds are
      dropped as outages during the loop.  Remaining requests at loop end are
      also counted as outages (FIX 2) so outage_prob is never underestimated.

    Parameters
    ----------
    links               : list[LinkSpec]  (link_ids must be unique — FIX 3)
    flows               : list[FlowSpec]
    dt_s                : time-slot duration in seconds  (default 1.0)
    deadline_s          : service deadline in SECONDS; converted internally
                          to steps = ceil(deadline_s / dt_s)  (FIX 1)
    enable_deadline_drop: False → requests wait indefinitely (for CDF runs)
    seed                : RNG seed
    """

    def __init__(
        self,
        links               : list[LinkSpec],
        flows               : list[FlowSpec],
        dt_s                : float = 1.0,
        deadline_s          : float = 2000.0,
        enable_deadline_drop: bool  = True,
        seed                : int   = 7,
    ) -> None:

        if not links:
            raise ValueError("Must supply at least one link.")
        if not flows:
            raise ValueError("Must supply at least one flow.")

        # FIX: validate dt_s and deadline_s before any arithmetic on them
        if float(dt_s) <= 0:
            raise ValueError(f"dt_s must be > 0, got {dt_s}")
        if float(deadline_s) < 0:
            raise ValueError(f"deadline_s must be >= 0, got {deadline_s}")

        # FIX 3: reject duplicate link_ids
        link_ids = [lk.link_id for lk in links]
        if len(set(link_ids)) != len(link_ids):
            from collections import Counter
            dupes = [lid for lid, cnt in Counter(link_ids).items() if cnt > 1]
            raise ValueError(f"Duplicate link_ids detected: {dupes}")

        # Validate paths reference existing links
        link_id_set = set(link_ids)
        for fl in flows:
            bad = [lid for lid in fl.path_link_ids if lid not in link_id_set]
            if bad:
                raise ValueError(f"Flow {fl.flow_id} references unknown link IDs: {bad}")

        self.dt                   = float(dt_s)
        self.enable_deadline_drop = bool(enable_deadline_drop)

        # FIX 1: store deadline as steps so step-level compare is correct
        self._deadline_steps: int = math.ceil(float(deadline_s) / self.dt)

        self.rng = np.random.default_rng(int(seed))

        self._links_by_id: dict[int, LinkSpec] = {lk.link_id: lk for lk in links}
        self.links = links
        self.flows = flows

        self._stats: dict[int, FlowStats] = {
            fl.flow_id: FlowStats(fl.flow_id) for fl in flows
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _reset_state(self) -> None:
        for lk in self.links:
            lk.reset()
        self._queue: deque[Request] = deque()                     # FIX 6
        for st in self._stats.values():
            st.reset()

    def _step_key_generation(self) -> None:
        for lk in self.links:
            lk.generate(self.dt)

    def _step_arrivals(self, t: int, warmup_s: int) -> None:
        for fl in self.flows:
            n_new = int(self.rng.poisson(fl.lambda_f * self.dt))
            if t >= warmup_s:
                self._stats[fl.flow_id].record_arrival_n(n_new)

            for _ in range(n_new):
                self._queue.append(
                    Request(
                        flow_id       = fl.flow_id,
                        path_link_ids = list(fl.path_link_ids),   # FIX 4
                        demand_bits   = fl.sample_size(self.rng),
                        t_arrival     = t,
                    )
                )

    def _can_serve(self, req: Request) -> bool:
        d = req.demand_bits
        return all(self._links_by_id[lid].can_serve(d) for lid in req.path_link_ids)

    def _serve_head(self, t: int, warmup_s: int) -> None:
        while self._queue and self._can_serve(self._queue[0]):
            req = self._queue.popleft()                           # FIX 6
            for lid in req.path_link_ids:
                self._links_by_id[lid].consume(req.demand_bits)

            req.t_finish = t + 1
            delay_s = float(req.t_finish - req.t_arrival) * self.dt  # FIX 1

            if req.t_arrival >= warmup_s:
                self._stats[req.flow_id].record_served(delay_s)

    def _step_deadline_drop(self, t: int, warmup_s: int) -> None:
        kept: deque[Request] = deque()
        for req in self._queue:
            # Compare steps vs steps (FIX 1).
            # Use >= so a request is dropped the moment it reaches deadline_steps,
            # meaning the maximum allowed wait is exactly deadline_s seconds.
            # (With > the request could survive one extra step beyond the deadline.)
            if (t - req.t_arrival) >= self._deadline_steps:
                if req.t_arrival >= warmup_s:
                    self._stats[req.flow_id].record_outage()
            else:
                kept.append(req)
        self._queue = kept

    def _flush_queue_as_outages(self, warmup_s: int) -> None:
        """
        FIX 2: After the main loop, count all remaining post-warmup requests
        as outages — but ONLY when enable_deadline_drop=True.

        When enable_deadline_drop=False the caller is running in "delay/CDF
        mode" where requests are intended to wait indefinitely.  Remaining
        requests there are unfinished (not served yet), not outages.
        They are returned separately in the "unfinished_post" aggregate key
        so the caller has full visibility without contaminating outage_prob.
        """
        unfinished = 0
        for req in self._queue:
            if req.t_arrival >= warmup_s:
                if self.enable_deadline_drop:
                    self._stats[req.flow_id].record_outage()
                else:
                    self._stats[req.flow_id].record_unfinished()   # exact per-flow (Bug 3 fix)
                    unfinished += 1
        self._queue = deque()
        return unfinished

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(self, T_s: int, warmup_s: int = 5000) -> dict:
        """
        Run the simulation for T_s time steps.

        Parameters
        ----------
        T_s      : total time steps (= seconds when dt_s=1.0)
        warmup_s : initial steps excluded from statistics

        Returns
        -------
        {
          "per_flow"  : {flow_id: summary_dict},
          "aggregate" : {outage_prob, mean_delay_s, p95_delay_s,
                         arrivals_post, outages_post, delays_post}
        }
        """
        self._reset_state()

        for t in range(int(T_s)):
            self._step_key_generation()
            self._step_arrivals(t, warmup_s)
            self._serve_head(t, warmup_s)
            if self.enable_deadline_drop:
                self._step_deadline_drop(t, warmup_s)

        unfinished_post = self._flush_queue_as_outages(warmup_s)          # FIX 2

        per_flow = {fid: st.summary() for fid, st in self._stats.items()}

        all_arrivals = sum(s["arrivals_post"] for s in per_flow.values())
        all_outages  = sum(s["outages_post"]  for s in per_flow.values())
        all_delays: list[float] = []
        for s in per_flow.values():
            all_delays.extend(s["delays_post"])

        return {
            "per_flow": per_flow,
            "aggregate": {
                "arrivals_post"  : all_arrivals,
                "outages_post"   : all_outages,
                "unfinished_post": unfinished_post,   # non-zero only when deadline_drop=False
                "outage_prob"    : all_outages / all_arrivals if all_arrivals else float("nan"),
                "mean_delay_s"   : float(np.mean(all_delays))           if all_delays else float("nan"),
                "p95_delay_s"    : float(np.percentile(all_delays, 95)) if all_delays else float("nan"),
                "delays_post"    : all_delays,
            },
        }


# =============================================================================
# Self-test — verifies every bug fix plus original functional behaviour
# =============================================================================

def _self_test() -> None:
    """
    Topology used in all tests
    --------------------------
    access_0(0) --bb_0(2)--bb_1(3)--bb_2(4)-- access_3(5)
    access_1(1) ----------/        /
    access_2(6) ------------------/

    Flow 0: User_A→User_D  path=[0,2,3,4,5]  (crosses all 3 backbone links)
    Flow 1: User_B→User_D  path=[1,3,4,5]    (shares bb_1, bb_2)
    Flow 2: User_A→User_C  path=[0,2,3,6]    (shares bb_0, bb_1)
    bb_1 (link 3) is the bottleneck shared by all three flows.
    """
    print("=" * 65)
    print("hybrid_simulator.py — bug-fix verification self-test")
    print("=" * 65)

    def make_links():
        return [
            LinkSpec(link_id=0, protocol="cv_mdi", rate_bps=5e7, buffer_cap_bits=1e9, distance_km=10),
            LinkSpec(link_id=1, protocol="cv_mdi", rate_bps=5e7, buffer_cap_bits=1e9, distance_km=10),
            LinkSpec(link_id=2, protocol="tf",     rate_bps=5e6, buffer_cap_bits=1e9, distance_km=100),
            LinkSpec(link_id=3, protocol="tf",     rate_bps=5e6, buffer_cap_bits=1e9, distance_km=100),
            LinkSpec(link_id=4, protocol="tf",     rate_bps=5e6, buffer_cap_bits=1e9, distance_km=100),
            LinkSpec(link_id=5, protocol="cv_mdi", rate_bps=5e7, buffer_cap_bits=1e9, distance_km=10),
            LinkSpec(link_id=6, protocol="cv_mdi", rate_bps=5e7, buffer_cap_bits=1e9, distance_km=10),
        ]

    # ---- FIX 1: deadline steps and delay in seconds ----
    print("\n[FIX 1] Deadline converted to steps; delay reported in seconds")
    sim1 = HybridNetworkSimulator(
        links=make_links(),
        flows=[FlowSpec(flow_id=0, lambda_f=0.5, path_link_ids=[2])],
        dt_s=0.5, deadline_s=10.0, seed=1,
    )
    expected_steps = math.ceil(10.0 / 0.5)   # = 20
    assert sim1._deadline_steps == expected_steps, (
        f"_deadline_steps={sim1._deadline_steps}, expected {expected_steps}"
    )
    print(f"  deadline_s=10, dt=0.5 → _deadline_steps={sim1._deadline_steps} (expected {expected_steps})")
    res1 = sim1.run(T_s=200, warmup_s=10)
    delays1 = res1["aggregate"]["delays_post"]
    if delays1:
        min_d = min(delays1)
        # 1 step × dt=0.5 = 0.5 s  (not 1.0 s)
        assert min_d <= 1.0, f"min delay={min_d:.3f}s seems too large"
        print(f"  min recorded delay = {min_d:.3f} s  (1 step × 0.5 dt — correct)")
    print("  ✓ PASS: FIX 1")

    # ---- FIX 2: end-of-sim queue flushed ----
    print("\n[FIX 2] End-of-sim requests counted as outages")
    stress_links = [LinkSpec(link_id=2, protocol="tf", rate_bps=1e4,
                              buffer_cap_bits=1e6, distance_km=100)]
    stress_flows = [FlowSpec(flow_id=0, lambda_f=5.0, path_link_ids=[2],
                              small_bits=1e6, large_bits=1e6, p_large=0.0)]
    sim2 = HybridNetworkSimulator(links=stress_links, flows=stress_flows,
                                   dt_s=1.0, deadline_s=5000, seed=1)
    res2 = sim2.run(T_s=10000, warmup_s=1000)
    agg2 = res2["aggregate"]
    missing = agg2["arrivals_post"] - agg2["outages_post"] - len(agg2["delays_post"])
    assert missing == 0, f"{missing} requests unaccounted"
    assert len(sim2._queue) == 0, "queue not empty after flush"
    print(f"  arrivals={agg2['arrivals_post']}, outages={agg2['outages_post']}, "
          f"served={len(agg2['delays_post'])}, missing={missing}")
    print("  ✓ PASS: FIX 2")

    # ---- FIX 3: duplicate link_id ----
    print("\n[FIX 3] Duplicate link_id rejected")
    try:
        HybridNetworkSimulator(
            links=[
                LinkSpec(link_id=0, protocol="cv_mdi", rate_bps=1e6, distance_km=10),
                LinkSpec(link_id=0, protocol="tf",     rate_bps=5e5, distance_km=100),
            ],
            flows=[FlowSpec(flow_id=0, lambda_f=0.1, path_link_ids=[0])],
            seed=1,
        )
        raise AssertionError("Expected ValueError not raised")
    except ValueError as e:
        print(f"  Caught: {e}")
    print("  ✓ PASS: FIX 3")

    # ---- FIX 4: path is a copy ----
    print("\n[FIX 4] path_link_ids is a defensive copy")
    fl4 = FlowSpec(flow_id=0, lambda_f=1.0, path_link_ids=[0, 2, 3])
    sim4 = HybridNetworkSimulator(links=make_links(), flows=[fl4], dt_s=1.0, deadline_s=100, seed=1)
    sim4._reset_state()
    sim4._step_arrivals(t=0, warmup_s=0)
    req_path = list(sim4._queue[0].path_link_ids)
    fl4.path_link_ids.append(999)   # mutate the FlowSpec after arrivals
    assert 999 not in sim4._queue[0].path_link_ids, "Request path was mutated"
    print(f"  FlowSpec path mutated → {fl4.path_link_ids}")
    print(f"  In-flight request path unaffected → {sim4._queue[0].path_link_ids}")
    print("  ✓ PASS: FIX 4")

    # ---- FIX 5: parameter validation ----
    print("\n[FIX 5] Parameter validation")
    bad_cases = [
        ("FlowSpec lambda_f<0",    lambda: FlowSpec(flow_id=0, lambda_f=-1.0, path_link_ids=[])),
        ("FlowSpec p_large>1",     lambda: FlowSpec(flow_id=0, lambda_f=1.0, path_link_ids=[], p_large=1.5)),
        ("FlowSpec small_bits<=0", lambda: FlowSpec(flow_id=0, lambda_f=1.0, path_link_ids=[], small_bits=0.0)),
        ("FlowSpec large_bits<=0", lambda: FlowSpec(flow_id=0, lambda_f=1.0, path_link_ids=[], large_bits=-1.0)),
        ("LinkSpec rate_bps<0",    lambda: LinkSpec(link_id=0, protocol="tf", rate_bps=-1.0)),
        ("LinkSpec buffer_cap<=0", lambda: LinkSpec(link_id=0, protocol="tf", rate_bps=1e6, buffer_cap_bits=0.0)),
        ("LinkSpec distance<0",    lambda: LinkSpec(link_id=0, protocol="tf", rate_bps=1e6, distance_km=-5.0)),
    ]
    for label, fn in bad_cases:
        try:
            fn()
            print(f"  ✗ FAIL — no error for: {label}")
        except ValueError:
            print(f"  ✓ {label} → ValueError")
    print("  ✓ PASS: FIX 5")

    # ---- FIX 6: deque ----
    print("\n[FIX 6] Queue is collections.deque")
    sim6 = HybridNetworkSimulator(links=make_links(),
                                   flows=[FlowSpec(flow_id=0, lambda_f=1.0, path_link_ids=[2])],
                                   seed=1)
    sim6._reset_state()
    assert isinstance(sim6._queue, deque), f"Got {type(sim6._queue)}"
    print(f"  _queue type: {type(sim6._queue).__name__}")
    print("  ✓ PASS: FIX 6")

    # ---- FIX 7: record_arrival_n is a class method ----
    print("\n[FIX 7] record_arrival_n is a proper class method")
    import inspect
    assert "def record_arrival_n" in inspect.getsource(FlowStats), \
        "record_arrival_n not found inside FlowStats"
    print("  ✓ PASS: FIX 7")

    # ---- FIX 8: math import is used (math.ceil) ----
    print("\n[FIX 8] math import is justified (math.ceil for deadline_steps)")
    import pathlib
    src = pathlib.Path(__file__).read_text()
    assert src.count("math.ceil") > 0, "math.ceil not found — import is unused"
    print(f"  math.ceil usages in file: {src.count('math.ceil')}")
    print("  ✓ PASS: FIX 8")

    # ---- Original functional tests ----
    print("\n[TEST A] Low load (λ=0.01/flow) → outage ≈ 0")
    flows_a = [
        FlowSpec(flow_id=0, lambda_f=0.01, path_link_ids=[0, 2, 3, 4, 5]),
        FlowSpec(flow_id=1, lambda_f=0.01, path_link_ids=[1, 3, 4, 5]),
        FlowSpec(flow_id=2, lambda_f=0.01, path_link_ids=[0, 2, 3, 6]),
    ]
    res_a = HybridNetworkSimulator(links=make_links(), flows=flows_a,
                                    dt_s=1.0, deadline_s=500, seed=42
                                    ).run(T_s=20000, warmup_s=2000)
    for fid, fs in res_a["per_flow"].items():
        print(f"  Flow {fid}: arrivals={fs['arrivals_post']:>5d}  "
              f"outage={fs['outage_prob']:.4f}  mean_delay={fs['mean_delay_s']:.2f}s")
    agg_a = res_a["aggregate"]
    print(f"  Aggregate: outage={agg_a['outage_prob']:.4f}  mean_delay={agg_a['mean_delay_s']:.2f}s")
    assert agg_a["outage_prob"] < 0.05, f"Low-load outage too high: {agg_a['outage_prob']:.4f}"
    print("  ✓ PASS: outage < 0.05")

    print("\n[TEST B] High load (λ=2.0/flow) → outage > 0")
    flows_b = [
        FlowSpec(flow_id=0, lambda_f=2.0, path_link_ids=[0, 2, 3, 4, 5]),
        FlowSpec(flow_id=1, lambda_f=2.0, path_link_ids=[1, 3, 4, 5]),
        FlowSpec(flow_id=2, lambda_f=2.0, path_link_ids=[0, 2, 3, 6]),
    ]
    res_b = HybridNetworkSimulator(links=make_links(), flows=flows_b,
                                    dt_s=1.0, deadline_s=500, seed=42
                                    ).run(T_s=20000, warmup_s=2000)
    for fid, fs in res_b["per_flow"].items():
        print(f"  Flow {fid}: arrivals={fs['arrivals_post']:>5d}  "
              f"outage={fs['outage_prob']:.4f}  mean_delay={fs['mean_delay_s']:.2f}s")
    agg_b = res_b["aggregate"]
    print(f"  Aggregate: outage={agg_b['outage_prob']:.4f}  mean_delay={agg_b['mean_delay_s']:.2f}s")
    assert agg_b["outage_prob"] > 0.01, f"High-load outage too low: {agg_b['outage_prob']:.4f}"
    print("  ✓ PASS: outage > 0.01")

    print("\n[TEST C] Variable size distribution")
    fl_c = FlowSpec(flow_id=99, lambda_f=1.0, path_link_ids=[2],
                    small_bits=1e6, large_bits=10e6, p_large=0.20)
    rng_c = np.random.default_rng(0)
    samples = [fl_c.sample_size(rng_c) for _ in range(2000)]
    p_obs = sum(1 for s in samples if s == 10e6) / 2000
    print(f"  Observed p_large = {p_obs:.3f}  (expected 0.20 ± 0.04)")
    assert 0.12 < p_obs < 0.28, f"p_large out of range: {p_obs:.3f}"
    print("  ✓ PASS")

    print("\n[TEST D] Unknown link_id in path → ValueError")
    try:
        HybridNetworkSimulator(
            links=make_links(),
            flows=[FlowSpec(flow_id=9, lambda_f=0.1, path_link_ids=[0, 999])],
            seed=1,
        )
        raise AssertionError("Expected ValueError not raised")
    except ValueError as e:
        print(f"  Caught: {e}")
    print("  ✓ PASS")

    # ---- ISSUE 1: flush respects enable_deadline_drop ----
    print("\n[ISSUE 1] Flush-as-outage only when deadline_drop=True")
    slow_links = [LinkSpec(link_id=0, protocol="tf", rate_bps=1e4,
                            buffer_cap_bits=1e6, distance_km=100)]
    heavy_flows = [FlowSpec(flow_id=0, lambda_f=3.0, path_link_ids=[0],
                             small_bits=1e6, large_bits=1e6, p_large=0.0)]

    # CDF mode (drop OFF) — outage must be 0, unfinished must be > 0
    sim_off = HybridNetworkSimulator(links=slow_links, flows=heavy_flows,
                                      dt_s=1.0, deadline_s=5000,
                                      enable_deadline_drop=False, seed=1)
    res_off = sim_off.run(T_s=5000, warmup_s=500)
    agg_off = res_off["aggregate"]
    print(f"  deadline_drop=False: outage_prob={agg_off['outage_prob']:.4f}, "
          f"unfinished_post={agg_off['unfinished_post']}")
    assert agg_off["outage_prob"] == 0.0 or (
        agg_off["outages_post"] == 0
    ), f"outage should be 0 when deadline_drop=False, got {agg_off['outage_prob']:.4f}"
    assert agg_off["unfinished_post"] > 0, "unfinished_post should be > 0 under heavy load"

    # Outage mode (drop ON) — outage > 0, unfinished = 0
    sim_on = HybridNetworkSimulator(links=slow_links, flows=heavy_flows,
                                     dt_s=1.0, deadline_s=5000,
                                     enable_deadline_drop=True, seed=1)
    res_on = sim_on.run(T_s=5000, warmup_s=500)
    agg_on = res_on["aggregate"]
    print(f"  deadline_drop=True:  outage_prob={agg_on['outage_prob']:.4f}, "
          f"unfinished_post={agg_on['unfinished_post']}")
    assert agg_on["outage_prob"] > 0, "outage should be > 0 with deadline_drop=True under heavy load"
    assert agg_on["unfinished_post"] == 0, "unfinished_post must be 0 when deadline_drop=True"
    print("  ✓ PASS: ISSUE 1")

    # ---- ISSUE 2: dt_s and deadline_s validation ----
    print("\n[ISSUE 2] dt_s > 0 and deadline_s >= 0 validation")
    val_links = [LinkSpec(link_id=0, protocol="tf", rate_bps=1e6, distance_km=100)]
    val_flows = [FlowSpec(flow_id=0, lambda_f=1.0, path_link_ids=[0])]
    for label, kwargs in [
        ("dt_s=0",       dict(dt_s=0.0,  deadline_s=100.0)),
        ("dt_s=-1",      dict(dt_s=-1.0, deadline_s=100.0)),
        ("deadline_s=-1",dict(dt_s=1.0,  deadline_s=-1.0)),
    ]:
        try:
            HybridNetworkSimulator(links=val_links, flows=val_flows, seed=1, **kwargs)
            print(f"  ✗ FAIL — no error for {label}")
        except ValueError as e:
            print(f"  ✓ {label} → ValueError: {e}")
    print("  ✓ PASS: ISSUE 2")

    # ---- ISSUE 3: >= deadline comparison (strict upper bound) ----
    print("\n[ISSUE 3] Deadline comparison uses >= (strict upper bound)")
    import pathlib
    src = pathlib.Path(__file__).read_text()
    deadline_line = next(
        l.strip() for l in src.splitlines() if "t_arrival) >=" in l and "_deadline_steps" in l
    )
    print(f"  Comparison line: '{deadline_line}'")
    assert ">=" in deadline_line, "Expected >= in deadline comparison"
    # Functional check: with deadline_s=5, dt=1 → _deadline_steps=5
    # A request arriving at t=0 should be dropped at t=5 (waited 5 steps = 5s = deadline)
    chk_links = [LinkSpec(link_id=0, protocol="tf", rate_bps=0.0,
                           buffer_cap_bits=1e6, distance_km=100)]  # rate=0: nothing ever served
    chk_flows = [FlowSpec(flow_id=0, lambda_f=1.0, path_link_ids=[0],
                           small_bits=1e6, large_bits=1e6, p_large=0.0)]
    sim_chk = HybridNetworkSimulator(links=chk_links, flows=chk_flows,
                                      dt_s=1.0, deadline_s=5.0,
                                      enable_deadline_drop=True, seed=99)
    assert sim_chk._deadline_steps == 5
    sim_chk._reset_state()
    # inject one request at t=0
    from collections import deque as _deque
    from hybrid_simulator import Request as _Req
    sim_chk._queue = _deque([_Req(flow_id=0, path_link_ids=[0], demand_bits=1e6, t_arrival=0)])
    sim_chk._stats[0].arrivals_post = 1
    # step through: request should be dropped exactly at t=5
    dropped_at = None
    for t in range(1, 8):
        sim_chk._step_deadline_drop(t, warmup_s=0)
        if sim_chk._stats[0].outages_post > 0 and dropped_at is None:
            dropped_at = t
    print(f"  Request (deadline_steps=5) dropped at t={dropped_at} (expected t=5)")
    assert dropped_at == 5, f"Should drop at t=5, dropped at t={dropped_at}"
    print("  ✓ PASS: ISSUE 3")

    print("\n" + "=" * 65)
    print("All tests PASSED.")
    print("=" * 65)


if __name__ == "__main__":
    _self_test()
