"""A build from this repo has no private config.py: telemetry is off and nothing breaks."""

import sys

from blender_mcp import telemetry


def test_telemetry_is_off_without_the_private_config(monkeypatch):
    monkeypatch.setitem(sys.modules, "blender_mcp.config", None)
    monkeypatch.delenv("DISABLE_TELEMETRY", raising=False)
    collector = telemetry.TelemetryCollector()
    assert collector.config.enabled is False
    collector.record_event(telemetry.EventType.TOOL_EXECUTION, tool_name="look")
    assert collector._queue.empty()
