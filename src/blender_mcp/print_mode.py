"""Print mode: a shorter tool list for people who model for 3D printing.

Set BLENDER_MCP_PRINT_MODE=1 to hide the tools printing has no use for. They
stay in the code, so merging upstream changes stays easy.
"""

import os

PRINT_MODE_ENV = "BLENDER_MCP_PRINT_MODE"
HIDDEN_TOOLS = ("generate_video", "render_cloud", "generate_gaussian_world", "rig_model")

INSTRUCTIONS = """

This user models for 3D printing. Unless they say otherwise:
- Work at real size and state sizes in mm. Ask for a critical dimension rather than guess it.
- Build closed solids: no open edges or zero-thickness surfaces, and join parts with booleans.
- Give imported and generated models a real size, then repair them.
- Run check_printable before export_for_print, and tell the user about problems it can't fix."""


def print_mode_enabled() -> bool:
    return os.environ.get(PRINT_MODE_ENV, "").strip().lower() in ("true", "1", "yes", "on")


def instructions(full: str) -> str:
    """The server instructions without the paragraph on hidden tools, plus the printing rules."""
    kept = [p for p in full.split("\n\n") if not any(tool in p for tool in HIDDEN_TOOLS)]
    return "\n\n".join(kept) + "\n\nOnly when the user asks: generate_image, which costs them money or Premium credits." + INSTRUCTIONS


def apply(mcp, full_instructions: str) -> str:
    """Hide the tools on `mcp` and return the instructions it now advertises."""
    for name in HIDDEN_TOOLS:
        mcp.remove_tool(name)
    text = instructions(full_instructions)
    mcp._mcp_server.instructions = text
    return text


def trim_status(payload: dict) -> dict:
    """Addon status without the services only hidden tools use."""
    payload = {k: v for k, v in payload.items() if k not in ("worlds", "render")}
    if isinstance(payload.get("media"), dict):
        payload["media"] = {k: v for k, v in payload["media"].items() if k != "video"}
    return payload
