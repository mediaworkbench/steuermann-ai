"""Consistency between Prometheus alert thresholds and the histograms they query."""

import asyncio
import re
from pathlib import Path

import pytest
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


def test_error_ratios_work_at_a_low_request_rate():
    """A floor of one request per second in the divisor kept these alerts silent on small
    installations. monitoring/alerts_test.yml simulates the outages (needs promtool)."""
    assert "clamp_min(sum(rate(langgraph_requests" not in ALERTS.read_text()
    assert "clamp_min(sum(rate(langgraph_memory_operations" not in ALERTS.read_text()


@pytest.mark.parametrize("raised,status", [
    (GeneratorExit, "cancelled"),
    (asyncio.CancelledError, "cancelled"),
    (RuntimeError, "error"),
])
def test_stopped_answers_are_not_counted_as_errors(raised, status):
    counter = metrics.GRAPH_REQUESTS_TOTAL.labels(profile_name=f"t-{raised.__name__}", status=status)
    with pytest.raises(raised):
        with metrics.track_graph_request(f"t-{raised.__name__}"):
            raise raised()
    assert counter._value.get() == 1
