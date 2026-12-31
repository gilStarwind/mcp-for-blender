"""Where this fork is installed from.

PyPI's `mcp-for-blender` is the original project, so everything that tells the
user (or a client config) how to run the server names this repo instead.
"""

REPO = "gilStarwind/mcp-for-blender"
SOURCE = f"git+https://github.com/{REPO}"
# What follows uvx on a command line that runs this fork's server.
UVX_ARGS = ["--from", SOURCE, "mcp-for-blender"]
RUN = " ".join(["uvx", *UVX_ARGS])
