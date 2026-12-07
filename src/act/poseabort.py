"""Live pose-loss abort: stop a complex leg once its binding mode is gone, not after it finishes.

Why it runs during production
-----------------------------
A pose can be intact after a short run and lost tens of nanoseconds later. A check at the start
then sees a healthy trajectory every time, and a check on the finished record comes after the GPU
time is spent. The abort therefore watches named ligand-receptor contacts while production runs.

Why the thresholds have to be measured
--------------------------------------
Contact distances taken from a crystal structure are too strict: unbiased MD at a physical
endpoint, with no alchemy at all, regularly exceeds some of them, and a gate on that standard
would abort correct runs. Thresholds should come from unbiased MD at the physical endpoints, for
example the 95th percentile of each contact distance. That asks whether a contact behaves as it
does at equilibrium. The values differ between ligands and edges, so they are passed in per case
and there is no default.

Design
------
* **Grace period.** No decision before `grace_fraction` of production. Early transients are not
  pose loss.
* **Windowed median, not instantaneous.** A single frame excursion is thermal motion. The decision
  uses the median over a trailing window per contact.
* **Consecutive confirmation.** The window must fail `consecutive_required` times in a row. One
  bad window is noise.
* **Off by default.** Enabling it changes what a run does, so it is opt-in. A run that exists to
  observe pose loss must not abort.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# The policy compares the RUN's trailing-window median with the UNBIASED q95. Those are different
# statistics: by construction unbiased MD retains every contact when its median is compared with
# its own q95, so a floor taken from a median-to-median comparison would be far too permissive.
#
# The default floor of 3 was set on runs with five calibrated contacts, where it separated the
# legs that held their pose (4 or 5 contacts retained) from those that lost it (2 retained) and
# left one contact of headroom. Set it for the number of contacts in use. The asymmetry matters:
# a false abort destroys real work, a missed abort only wastes GPU time.
DEFAULT_MINIMUM_RETAINED = 3
DEFAULT_GRACE_FRACTION = 0.25
DEFAULT_WINDOW = 200
DEFAULT_CONSECUTIVE_REQUIRED = 3


def retained_contacts(values_by_contact, thresholds_nm, minimum_samples=1):
    """THE contact-retention rule. One definition, used live and post-hoc.

    A contact is retained when the **median** of its distances is inside its calibrated
    threshold. `values_by_contact` maps contact name -> distances in nm at whatever aggregation
    the caller has: a trailing window of frames during a run, or the per-lambda-state medians
    from a finished record. The rule does not change with the aggregation, which is the point --
    a live abort and a check on the finished record that disagree can abort a run the check
    would have passed.

    Contacts with fewer than `minimum_samples` values are treated as un-evidenced and excluded
    from the retained set rather than counted as lost; a slow-to-populate contact is not a
    broken one.

    Returns (retained_names, per_contact) where per_contact carries the median and the limit for
    every tracked contact, so a report can say which contact failed and by how much.
    """
    retained, per_contact = [], {}
    for name, limit in sorted((thresholds_nm or {}).items()):
        values = [float(v) for v in (values_by_contact.get(name) or [])]
        row = {"limit_nm": float(limit), "samples": len(values), "median_nm": None,
               "retained": None}
        if len(values) >= max(1, int(minimum_samples)):
            median = float(np.median(np.asarray(values, dtype=float)))
            row["median_nm"] = median
            row["retained"] = median <= float(limit)
            if row["retained"]:
                retained.append(name)
        per_contact[name] = row
    return sorted(retained), per_contact


class PoseLostAbort(RuntimeError):
    """Raised inside the sampling loop when the binding mode is gone beyond recovery."""

    def __init__(self, report):
        self.report = dict(report)
        super().__init__(report.get("message", "pose lost"))


@dataclass
class PoseAbortPolicy:
    """Decides whether a leg has lost its pose, from a trailing window of contact distances.

    `thresholds_nm` maps contact name -> retention limit, and must come from a calibration for
    this ligand pair. An empty mapping disables the policy. There is deliberately no built-in
    threshold, because distances taken from a crystal structure are tighter than unbiased MD
    sustains.
    """

    thresholds_nm: dict
    minimum_retained: int = DEFAULT_MINIMUM_RETAINED
    grace_fraction: float = DEFAULT_GRACE_FRACTION
    window: int = DEFAULT_WINDOW
    consecutive_required: int = DEFAULT_CONSECUTIVE_REQUIRED
    _consecutive: int = field(default=0, init=False, repr=False)
    _checks: int = field(default=0, init=False, repr=False)

    def __post_init__(self):
        self.thresholds_nm = {str(k): float(v) for k, v in (self.thresholds_nm or {}).items()}
        self.minimum_retained = int(self.minimum_retained)
        self.grace_fraction = float(self.grace_fraction)
        self.window = max(1, int(self.window))
        self.consecutive_required = max(1, int(self.consecutive_required))
        if not 0.0 <= self.grace_fraction < 1.0:
            raise ValueError("grace_fraction must be in [0, 1)")
        if self.minimum_retained < 0:
            raise ValueError("minimum_retained must be non-negative")

    @property
    def enabled(self):
        return bool(self.thresholds_nm)

    def retained(self, series):
        """Contacts whose trailing-window median is inside the calibrated threshold.

        Delegates to `retained_contacts` so the live abort and a check on the finished record
        cannot drift apart -- they are the same rule applied to different aggregations.
        """
        window = {name: (series.get(name) or [])[-self.window:] for name in self.thresholds_nm}
        held, _ = retained_contacts(window, self.thresholds_nm, minimum_samples=self.window)
        return held

    def evaluate(self, series, progress):
        """Return a report dict; `report["abort"]` is True when the leg should stop.

        `progress` is the fraction of production completed, in [0, 1].
        """
        if not self.enabled:
            return {"abort": False, "reason": "disabled"}
        if progress < self.grace_fraction:
            return {"abort": False, "reason": "within grace period", "progress": progress}
        # Every tracked contact needs a full window before any verdict, or a slow-to-populate
        # contact would count as lost purely for having fewer samples.
        if any(len(series.get(name) or []) < self.window for name in self.thresholds_nm):
            return {"abort": False, "reason": "insufficient samples", "progress": progress}

        self._checks += 1
        held = self.retained(series)
        if len(held) >= self.minimum_retained:
            self._consecutive = 0
            return {"abort": False, "reason": "pose retained", "retained": held,
                    "progress": progress}
        self._consecutive += 1
        report = {
            "abort": self._consecutive >= self.consecutive_required,
            "reason": "pose lost",
            "retained": held,
            "retained_count": len(held),
            "minimum_retained": self.minimum_retained,
            "consecutive_failures": self._consecutive,
            "consecutive_required": self.consecutive_required,
            "checks": self._checks,
            "progress": progress,
            "thresholds_nm": dict(self.thresholds_nm),
        }
        if report["abort"]:
            report["message"] = (
                f"pose lost at {progress:.0%} of production: only {len(held)} of "
                f"{len(self.thresholds_nm)} calibrated contacts retained "
                f"(minimum {self.minimum_retained}) across {self._consecutive} consecutive checks")
        return report


def policy_from_options(options):
    """Build a policy from the ``pose_abort`` entry of ``act_kwargs``, or None if not configured.

    Returning None rather than a disabled policy keeps the sampler's hot path free of a call that
    can never fire.
    """
    if not options:
        return None
    thresholds = options.get("thresholds_nm") or {}
    if not thresholds:
        return None
    return PoseAbortPolicy(
        thresholds_nm=thresholds,
        minimum_retained=options.get("minimum_retained", DEFAULT_MINIMUM_RETAINED),
        grace_fraction=options.get("grace_fraction", DEFAULT_GRACE_FRACTION),
        window=options.get("window", DEFAULT_WINDOW),
        consecutive_required=options.get("consecutive_required", DEFAULT_CONSECUTIVE_REQUIRED))
