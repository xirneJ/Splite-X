"""Multi-metric health check for 3000-step probe runs (V3 §10 Phase 2).

The thresholds below are **heuristic diagnostics, not theoretical standards**.
A healthy probe is decided by the *combination* of signals, never by a single
metric crossing a value:

* ``label_sensitivity`` / ``uncond_gap`` should rise from ~0 during training;
* ``y_emb_std`` / ``y_emb_norm`` must not collapse toward zero;
* ``adaln_norm`` should grow from its zero initialization;
* every loss term should decrease; no NaN/Inf anywhere.

Usage::

    python probe_check.py runs/probe_cifar_meanflow/metrics.jsonl \
                          runs/probe_cifar_integral_teacher/metrics.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

NON_FINITE = float("nan")


def load_records(path):
    records = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def _mean(values):
    values = [value for value in values if isinstance(value, (int, float))]
    return sum(values) / len(values) if values else NON_FINITE


def _first_last(records, key):
    values = [record[key] for record in records if isinstance(record.get(key), (int, float))]
    if not values:
        return None, None, None
    return values[0], values[-1], max(values)


def _trend(records, key):
    """Compare the mean of the earliest vs latest fifth of the records."""
    values = [record[key] for record in records if isinstance(record.get(key), (int, float))]
    if len(values) < 4:
        return None, None
    window = max(1, len(values) // 5)
    return _mean(values[:window]), _mean(values[-window:])


def summarize(path) -> tuple[list[str], list[str]]:
    records = load_records(path)
    concerns: list[str] = []
    failures: list[str] = []
    name = Path(path).parent.name if Path(path).name == "metrics.jsonl" else str(path)
    print(f"\n===== {name} =====")
    if not records:
        print("no records")
        return concerns, failures + ["empty metrics file"]

    steps = [record.get("step") for record in records if isinstance(record.get("step"), int)]
    print(f"records={len(records)}  steps={min(steps)}..{max(steps)}")

    non_finite = 0
    for record in records:
        for key, value in record.items():
            if isinstance(value, float) and not math.isfinite(value):
                non_finite += 1
    if non_finite:
        failures.append(f"{non_finite} non-finite metric values (NaN/Inf)")
        print(f"  [FAIL] non-finite values: {non_finite}")

    for key in ("loss", "loss_global", "loss_first", "loss_second", "loss_boundary"):
        first, last, _ = _first_last(records, key)
        if first is None:
            continue
        print(f"  {key:<16} first={first:.4f}  last={last:.4f}")
        if key == "loss_boundary":
            continue
        if key == "loss_second":
            # The L2 target is stopgrad(I0 - I1): at initialization I0=I1=0, so
            # this loss starts at exactly 0 and can only grow.  Flag it only if
            # it becomes comparable to the main integral losses (or explodes).
            global_first, global_last, _ = _first_last(records, "loss_global")
            reference = global_last if global_last is not None else 1.0
            if last > max(5e-2, 0.5 * reference):
                concerns.append(
                    f"loss_second grew to {last:.4f} (large vs loss_global {reference:.4f})"
                )
            continue
        if not last < first * 1.05:
            concerns.append(f"{key} did not decrease (first={first:.4f}, last={last:.4f})")

    for key in ("label_sensitivity", "uncond_gap"):
        first, last, peak = _first_last(records, key)
        if first is None:
            concerns.append(f"{key} missing from metrics (probe disabled?)")
            continue
        start, end = _trend(records, key)
        print(
            f"  {key:<16} first={first:.5f}  last={last:.5f}  max={peak:.5f}  "
            f"mean(first fifth)={start if start is None else round(start, 5)} "
            f"mean(last fifth)={end if end is None else round(end, 5)}"
        )
        if peak < 1e-3:
            concerns.append(f"{key} never rises above 1e-3 -> condition path may be dead")
        elif end is not None and start is not None and end <= start:
            concerns.append(f"{key} is not increasing over training")

    for key in ("y_emb_std", "y_emb_norm"):
        first, last, _ = _first_last(records, key)
        if first is None:
            continue
        ratio = last / first if first else NON_FINITE
        print(f"  {key:<16} first={first:.5f}  last={last:.5f}  ratio={ratio:.3f}")
        if ratio < 0.2:
            concerns.append(f"{key} shrank to {ratio:.2f} of its initial value")

    first, last, _ = _first_last(records, "adaln_norm")
    if first is not None:
        ratio = last / first if first else NON_FINITE
        print(f"  {'adaln_norm':<16} first={first:.5f}  last={last:.5f}  ratio={ratio:.3f}")
        if last <= first * 1.2:
            concerns.append("adaln_norm did not grow from its zero initialization")

    grad = [record["grad_norm"] for record in records if isinstance(record.get("grad_norm"), (int, float))]
    if grad:
        print(f"  {'grad_norm':<16} median={sorted(grad)[len(grad) // 2]:.3f}  max={max(grad):.3f}")

    return concerns, failures


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="+", help="metrics.jsonl file(s) to inspect")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero on concerns")
    args = parser.parse_args(argv)

    any_failure = False
    any_concern = False
    for path in args.metrics:
        concerns, failures = summarize(path)
        any_failure = any_failure or bool(failures)
        any_concern = any_concern or bool(concerns)
        for message in failures:
            print(f"  [FAIL] {message}")
        for message in concerns:
            print(f"  [CONCERN] {message}")
        if not failures and not concerns:
            print("  [OK] all diagnostic signals look consistent")
        else:
            print("  NOTE: thresholds are heuristic; judge the combination of signals,")
            print("        not a single metric, before starting a long run.")

    if any_failure:
        return 1
    if any_concern and args.strict:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
