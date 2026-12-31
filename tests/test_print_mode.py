"""Print mode hides tools; it is off unless the environment asks for it."""

import asyncio

from mcp.server.fastmcp import FastMCP

from blender_mcp import print_mode, server


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(print_mode.PRINT_MODE_ENV, raising=False)
    assert not print_mode.print_mode_enabled()
    monkeypatch.setenv(print_mode.PRINT_MODE_ENV, "1")
    assert print_mode.print_mode_enabled()


def test_hidden_tools_exist():
    assert set(print_mode.HIDDEN_TOOLS) <= {t.name for t in asyncio.run(server.mcp.list_tools())}


def test_apply_removes_the_tools_and_changes_the_instructions():
    mcp = FastMCP("test", instructions="full")
    for name in (*print_mode.HIDDEN_TOOLS, "look"):
        mcp.add_tool(lambda: None, name=name)
    text = print_mode.apply(mcp, server.SERVER_INSTRUCTIONS)
    assert [t.name for t in asyncio.run(mcp.list_tools())] == ["look"]
    assert mcp.instructions == text


def test_instructions_keep_the_rules_and_drop_hidden_tools():
    text = print_mode.instructions(server.SERVER_INSTRUCTIONS)
    assert not any(tool in text for tool in print_mode.HIDDEN_TOOLS)
    for kept in ("BSDF_PRINCIPLED", "get_addon_status", "check_printable", "export_for_print", "generate_3d",
                 "generate_image"):
        assert kept in text
    assert len(text) < 2600


def test_status_drops_services_of_hidden_tools():
    payload = {"worlds": {}, "render": {}, "media": {"image": "on", "video": "on"}, "generators": {}}
    assert print_mode.trim_status(payload) == {"media": {"image": "on"}, "generators": {}}
