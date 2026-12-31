"""Run check_printable's and export_for_print's scripts in a real Blender.

    blender -b --factory-startup --python-exit-code 1 --python tests/blender_printing_smoke.py -- [output folder]
"""
import contextlib
import importlib.util
import io
import math
import os
import struct
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile

import bmesh
import bpy

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "blender_mcp")


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SRC, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


blender_scripts, printing = load("blender_scripts"), load("printing")


def run(script, args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(blender_scripts.build(script, args), {"bpy": bpy})
    return blender_scripts.parse_result(out.getvalue())


def check(*names, mm=None, wall=0.8):
    data = run(*printing.build_check(list(names) or None, mm, wall, 45.0))
    assert "error" not in data, data
    return {o["name"]: o for o in data["objects"]}, data


def export(path, *names, mm=None, overwrite=False):
    return run(*printing.build_export(path, list(names) or None, mm, overwrite))


def cube(name, size, at=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=1, location=at)
    o = bpy.context.object
    o.name = name
    o.scale = size
    return o


def edit(o, change):
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bm.faces.ensure_lookup_table()
    change(bm)
    bm.to_mesh(o.data)
    bm.free()


bpy.ops.wm.read_factory_settings(use_empty=True)
folder = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else tempfile.mkdtemp()

cube("Good", (0.04, 0.03, 0.02), (0.1, 0.1, 0.5))
o = check("Good")[0]["Good"]
assert o["size"] == [40, 30, 20] and o["volume_cm3"] == 24 and o["shells"] == 1, o
assert not (o["open_edges"] or o["non_manifold_edges"] or o["flipped_edges"] or o["inside_out"] or o["thin"]), o
assert o["overhang_mm2"] == 0 and o["bed_contact_mm2"] == 1200, o

edit(cube("Hole", (0.04, 0.04, 0.04)), lambda bm: bm.faces.remove(bm.faces[0]))
o = check("Hole")[0]["Hole"]
assert o["open_edges"] == 4 and o["walls_skipped"], o

edit(cube("OneFlipped", (0.04, 0.04, 0.04)), lambda bm: bm.faces[0].normal_flip())
assert check("OneFlipped")[0]["OneFlipped"]["flipped_edges"] == 4

edit(cube("InsideOut", (0.04, 0.04, 0.04)), lambda bm: [f.normal_flip() for f in bm.faces])
assert check("InsideOut")[0]["InsideOut"]["inside_out"]

mirrored = cube("Mirrored", (-0.04, 0.04, 0.04))
assert not check("Mirrored")[0]["Mirrored"]["inside_out"]

edit(cube("Split", (0.04, 0.04, 0.04)), lambda bm: bmesh.ops.split_edges(bm, edges=bm.edges))
assert check("Split")[0]["Split"]["open_edges"] == 0

cube("Plate", (0.04, 0.04, 0.0005))
o = check("Plate")[0]["Plate"]
assert o["thin"]["percent"] > 90 and o["thin"]["thinnest"] == 0.5, o

bpy.ops.mesh.primitive_uv_sphere_add(radius=0.02, segments=64, ring_count=32)
bpy.context.object.name = "Ball"
o = check("Ball")[0]["Ball"]
# The cap steeper than 45 degrees from vertical: 2*pi*r^2*(1 - cos 45).
assert abs(o["overhang_mm2"] - 2 * math.pi * 400 * (1 - math.cos(math.pi / 4))) < 60 and not o["thin"], o

bpy.ops.mesh.primitive_plane_add(size=0.04)
sheet = bpy.context.object
sheet.name = "Sheet"
assert check("Sheet")[0]["Sheet"]["open_edges"] == 4
sheet.modifiers.new("Solidify", "SOLIDIFY").thickness = 0.002
o = check("Sheet")[0]["Sheet"]
assert o["size"] == [40, 40, 2] and o["open_edges"] == 0, "modifiers must be applied"

two = cube("Two", (0.01, 0.01, 0.01))
edit(two, lambda bm: bmesh.ops.create_cube(bm, size=1, matrix=__import__("mathutils").Matrix.Translation((3, 0, 0))))
assert check("Two")[0]["Two"]["shells"] == 2

cube("Millimetres", (40, 30, 20))
assert check("Millimetres", mm=1)[0]["Millimetres"]["size"] == [40, 30, 20]
bpy.context.scene.unit_settings.scale_length = 0.001
assert check("Millimetres")[0]["Millimetres"]["size"] == [40, 30, 20]
bpy.context.scene.unit_settings.scale_length = 1.0

child = cube("Child", (0.01, 0.01, 0.01), (0.2, 0.1, 0.5))
child.parent = bpy.data.objects["Good"]
child.matrix_parent_inverse = bpy.data.objects["Good"].matrix_world.inverted()
bpy.context.view_layer.update()
before = [(x.name, tuple(map(tuple, x.matrix_world))) for x in bpy.data.objects]

named = bpy.data.objects["Good"]
named.name = 'Good <"A&B">'
path = os.path.join(folder, "pair.3mf")
if os.path.exists(path):
    os.remove(path)
result = export(path, named.name)
assert "error" not in result, result
with zipfile.ZipFile(path) as z:
    assert z.testzip() is None
    root = ET.fromstring(z.read("3D/3dmodel.model"))
ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
assert root.get("unit") == "millimeter"
objects = root.findall(".//m:object", ns)
assert [x.get("name") for x in objects] == ['Good <"A&B">', "Child"], objects
points = [[tuple(float(v.get(k)) for k in "xyz") for v in x.findall(".//m:vertex", ns)] for x in objects]
assert [len(p) for p in points] == [8, 8]
assert min(p[0] for p in points[0]) == 0 and abs(max(p[0] for p in points[0]) - 40) < 1e-3
assert abs(min(p[0] for p in points[1]) - 115) < 1e-3, "objects keep their arrangement"
assert "already exists" in export(path, named.name)["error"]
assert "error" not in export(path, named.name, overwrite=True)

stl = os.path.join(folder, "pair.stl")
if os.path.exists(stl):
    os.remove(stl)
assert "error" not in export(stl, named.name)
data = open(stl, "rb").read()
assert struct.unpack("<I", data[80:84])[0] == 24 and len(data) == 84 + 24 * 50

named.name = "Good"
assert before == [(x.name, tuple(map(tuple, x.matrix_world))) for x in bpy.data.objects], "the scene must not change"
assert sorted(f for f in os.listdir(folder) if f.startswith("tmp")) == []

child.hide_set(True)
_, data = check("Good")
assert "Child" in data["warnings"][0]
assert "Hidden" in run(*printing.build_check(["Child"], None, 0.8, 45.0))["error"]
assert "No object" in run(*printing.build_check(["Nope"], None, 0.8, 45.0))["error"]
assert "not saved" in export(None, "Good")["error"]
assert "absolute" in export("pair.3mf", "Good")["error"]

import time
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=8, radius=0.05)
bpy.context.object.name = "Dense"
start = time.time()
o = check("Dense")[0]["Dense"]
middle = time.time()
assert "error" not in export(os.path.join(folder, "dense.3mf"), "Dense", overwrite=True)
print(f"dense: {o['triangles']} triangles, check {middle - start:.1f}s, export {time.time() - middle:.1f}s")
print(printing.format_check(check("Good", "Hole", "Plate", "Ball", "Two")[1], printing.DEFAULT_BED_MM, 0.8, 45.0))
print("PRINTING SMOKE OK")
