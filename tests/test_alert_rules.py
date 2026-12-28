"""Consistency between Prometheus alert thresholds and the histograms they query."""

import re
from pathlib import Path

import yaml

from universal_agentic_framework.monitoring import metrics

ALERTS = Path(__file__).resolve().parents[1] / "monitoring" / "alerts.yml"


def test_latency_alert_threshold_is_below_the_largest_bucket():
    """histogram_quantile never returns more than the largest finite bucket, so a
    threshold at or above it can never fire."""
    rules = [r for g in yaml.safe_load(ALERTS.read_text())["groups"] for r in g["rules"]]
    expr = next(r["expr"] for r in rules if r.get("alert") == "P95LatencyHigh")
    threshold = float(re.search(r">\s*([\d.]+)\s*$", expr).group(1))

    histogram = next(
        m for m in vars(metrics).values()
        if getattr(m, "_name", None) == "langgraph_request_duration_seconds"
    )
    largest = max(b for b in histogram._upper_bounds if b != float("inf"))

    assert threshold < largest
