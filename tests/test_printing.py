"""check_printable and export_for_print, without Blender (blender_printing_smoke.py runs the scripts)."""

import ast
import asyncio

import pytest

from blender_mcp import blender_scripts, printing, server

GOOD = {"name": "Bracket", "triangles": 12, "size": [40, 30, 20], "volume_cm3": 24, "shells": 1, "open_edges": 0,
        "non_manifold_edges": 0, "flipped_edges": 0, "inside_out": False, "negative_shells": 0,
        "bed_contact_mm2": 1200, "overhang_mm2": 0, "thin": None}


def check(**changes):
    return printing.format_check({"objects": [{**GOOD, **changes}], "mm_per_unit": 1000.0, "warnings": []},
                                 printing.DEFAULT_BED_MM, 0.8, 45.0)


@pytest.mark.parametrize("script", [printing.CHECK, printing.EXPORT])
def test_scripts_compile(script):
    ast.parse(blender_scripts.build(script, {}))


def test_a_clean_mesh_is_printable():
    text = check()
    assert "Bracket: printable | 40 x 30 x 20 mm" in text and "wrong unit" not in text


def test_problems_are_reported():
    assert "PROBLEMS" in check(open_edges=4) and "4 open edges" in check(open_edges=4)
    assert "does not fit" in check(size=[400, 30, 20])
    assert "0.5 mm" in check(thin={"percent": 97.0, "thinnest": 0.5, "at": [0, 0, 0]})


def test_implausible_sizes_question_the_unit():
    assert "wrong unit" in check(size=[40000, 30000, 20000])
    assert "wrong unit" in check(size=[0.04, 0.03, 0.02])


def test_fits_may_turn_about_z_only():
    assert printing.fits([100, 200, 50], [200, 100, 50])
    assert not printing.fits([10, 10, 60], [200, 100, 50])


def test_tools_pass_arguments_and_errors(monkeypatch):
    seen = []

    def run(script, args):
        seen.append((script, args))
        return {"error": "No object named 'X'"}

    monkeypatch.setattr(server, "_run_script", run)
    assert asyncio.run(server.check_printable(None, objects=["X"])) == "Error: No object named 'X'"
    assert asyncio.run(server.export_for_print(None, path="/a/b.stl", mm_per_unit=1)) == "Error: No object named 'X'"
    assert seen[0][0] is printing.CHECK and seen[0][1]["objects"] == ["X"]
    assert seen[1][1] == {"path": "/a/b.stl", "objects": None, "mm_per_unit": 1, "overwrite": False}


def test_bad_arguments_never_reach_blender(monkeypatch):
    monkeypatch.setattr(server, "_run_script", lambda *a: pytest.fail("ran"))
    assert "Error" in asyncio.run(server.check_printable(None, bed_mm=[1, 2]))
    assert "Error" in asyncio.run(server.check_printable(None, min_wall_mm=0))
    assert "Error" in asyncio.run(server.export_for_print(None, mm_per_unit=0))
