"""3D printing: check that meshes will print, and export them in millimetres.

The scripts run inside Blender through execute_code, like blender_scripts, so
they work with every addon already installed. They read the evaluated mesh
(modifiers applied, world transform included) and never change the scene.
"""

# Creality K2 Plus build volume.
DEFAULT_BED_MM = (350.0, 350.0, 350.0)

# Shared by both scripts: which objects, and each one as welded triangles in mm.
_COLLECT = r'''
import bpy, math, os
import numpy as np

scene = bpy.context.scene
MM = float(ARGS.get("mm_per_unit") or scene.unit_settings.scale_length * 1000.0)
SOLID = {"MESH", "CURVE", "SURFACE", "FONT", "META"}
warnings = []

def pick():
    names = ARGS.get("objects") or []
    if names:
        missing = [n for n in names if bpy.data.objects.get(n) is None]
        if missing:
            return None, "No object named " + ", ".join(repr(n) for n in missing)
        found = []
        for n in names:
            root = bpy.data.objects[n]
            for o in [root, *root.children_recursive]:
                if o not in found:
                    found.append(o)
    else:
        found = [o for o in bpy.context.selected_objects if o.type in SOLID]
        if not found:
            found = [o for o in scene.objects if o.type in SOLID and o.visible_get()]
    found = [o for o in found if o.type in SOLID]
    # Blender doesn't evaluate hidden objects, so their modifiers would be lost.
    hidden = [o.name for o in found if not o.visible_get()]
    if set(hidden) & set(names):
        return None, "Hidden in the viewport, unhide first: " + ", ".join(sorted(set(hidden) & set(names)))
    if hidden:
        warnings.append("skipped hidden children: " + ", ".join(hidden))
    found = [o for o in found if o.name not in hidden]
    if not found:
        return None, "No visible mesh objects to use"
    return found, None

def triangles(obj, dg):
    """Vertices (mm, world space) and triangles, welded so shared corners are shared."""
    if obj.mode == "EDIT":
        obj.update_from_editmode()
    ev = obj.evaluated_get(dg)
    mesh = ev.to_mesh()
    if mesh is None:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    try:
        mesh.calc_loop_triangles()
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        tri = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", tri)
        mat = np.array(ev.matrix_world, dtype=np.float64)
    finally:
        ev.to_mesh_clear()
    v = (co.reshape(-1, 3).astype(np.float64) @ mat[:3, :3].T + mat[:3, 3]) * MM
    t = tri.reshape(-1, 3).astype(np.int64)
    if np.linalg.det(mat[:3, :3]) < 0:
        t = t[:, ::-1]  # a mirrored object turns its faces inside out
    if not len(t):
        return np.zeros((0, 3)), t
    # Imported meshes split vertices along seams; weld within 0.001 mm.
    _, first, inverse = np.unique(np.round(v, 3), axis=0, return_index=True, return_inverse=True)
    v, t = v[first], inverse.reshape(-1)[t]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
    used, t = np.unique(t, return_inverse=True)
    return v[used], t.reshape(-1, 3)

def edge_report(v, t):
    a = np.concatenate([t[:, 0], t[:, 1], t[:, 2]])
    b = np.concatenate([t[:, 1], t[:, 2], t[:, 0]])
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    _, inv, count = np.unique(lo * len(v) + hi, return_inverse=True, return_counts=True)
    direction = np.bincount(inv.reshape(-1), weights=np.where(a < b, 1, -1))
    return {
        "open_edges": int((count == 1).sum()),
        "non_manifold_edges": int((count > 2).sum()),
        "flipped_edges": int(((count == 2) & (direction != 0)).sum()),
    }

def signed_volumes(v, t):
    p = v - v.mean(axis=0)
    return np.einsum("ij,ij->i", p[t[:, 0]], np.cross(p[t[:, 1]], p[t[:, 2]])) / 6.0

objs, problem = pick()
if problem:
    return {"error": problem}
dg = bpy.context.evaluated_depsgraph_get()
dg.update()
chosen = {o.name for o in objs}
instancers = sorted({i.parent.original.name for i in dg.object_instances
                     if i.is_instance and i.parent and i.parent.original.name in chosen})
if instancers:
    warnings.append("instances are not included, realize them first: " + ", ".join(instancers))
for o in objs:
    off = [m.name for m in o.modifiers if m.show_render and not m.show_viewport]
    if off:
        warnings.append(f"{o.name}: modifiers off in the viewport are not applied: " + ", ".join(off))
'''

CHECK = _COLLECT + r'''
from mathutils import Vector
from mathutils.bvhtree import BVHTree

MIN_WALL = float(ARGS["min_wall_mm"])
OVERHANG = math.sin(math.radians(float(ARGS["overhang_deg"])))
SAMPLES = 4000
MAX_WALL_TRIS = 1_000_000

def shells(v, t):
    """Shell number of every triangle: triangles joined by shared vertices."""
    label = np.arange(len(v))
    a = np.concatenate([t[:, 0], t[:, 1]])
    b = np.concatenate([t[:, 1], t[:, 2]])
    while True:
        before = label.copy()
        low = np.minimum(label[a], label[b])
        np.minimum.at(label, label[a], low)
        np.minimum.at(label, label[b], low)
        while True:
            hop = label[label]
            if np.array_equal(hop, label):
                break
            label = hop
        if np.array_equal(before, label):
            break
    return np.unique(label[t[:, 0]], return_inverse=True)[1].reshape(-1)

def thin_walls(v, t, normal, area):
    """Rays from points spread evenly over the surface, inward to the opposite wall."""
    rng = np.random.default_rng(0)
    pick = rng.choice(len(t), size=SAMPLES, p=area / area.sum())
    u, w = rng.random((2, SAMPLES, 1))
    fold = (u + w) > 1
    u, w = np.where(fold, 1 - u, u), np.where(fold, 1 - w, w)
    p0, p1, p2 = (v[t[pick, i]] for i in range(3))
    points = p0 + u * (p1 - p0) + w * (p2 - p0)
    tree = BVHTree.FromPolygons(v.tolist(), t.tolist(), all_triangles=True)
    thin, least, where = 0, None, None
    for point, n in zip(points, normal[pick]):
        inward = Vector(-n)
        hit, hit_normal, _, dist = tree.ray_cast(Vector(point) + inward * 0.001, inward, MIN_WALL)
        # Only a wall facing away counts: near a corner the ray meets a side at a slant.
        if hit is None or hit_normal.dot(inward) < 0.5:
            continue
        thin += 1
        if least is None or dist < least:
            least, where = dist, point
    if not thin:
        return None
    return {"percent": round(100.0 * thin / SAMPLES, 1), "thinnest": round(least + 0.001, 2),
            "at": [round(float(c) / MM, 4) for c in where]}

out = []
for o in objs:
    v, t = triangles(o, dg)
    if not len(t):
        out.append({"name": o.name, "empty": True})
        continue
    cross = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    length = np.linalg.norm(cross, axis=1)
    area = length / 2.0
    normal = cross / np.maximum(length, 1e-12)[:, None]
    lo, hi = v.min(axis=0), v.max(axis=0)
    volumes = signed_volumes(v, t)
    shell = shells(v, t)
    entry = {"name": o.name, "triangles": len(t), "size": [round(float(s), 2) for s in hi - lo],
             "volume_cm3": round(float(volumes.sum()) / 1000.0, 3), "shells": int(shell.max()) + 1}
    entry.update(edge_report(v, t))
    closed = not (entry["open_edges"] or entry["non_manifold_edges"] or entry["flipped_edges"])
    entry["inside_out"] = bool(closed and volumes.sum() < 0)
    entry["negative_shells"] = int((np.bincount(shell, weights=volumes) < 0).sum()) if closed else 0
    on_bed = (v[t][:, :, 2] <= lo[2] + 0.05).all(axis=1)
    entry["bed_contact_mm2"] = round(float(area[on_bed].sum()), 1)
    over = (-normal[:, 2] > OVERHANG + 1e-4) & ~on_bed
    entry["overhang_mm2"] = round(float(area[over].sum()), 1)
    if len(t) > MAX_WALL_TRIS:
        entry["walls_skipped"] = True
    elif closed and not entry["inside_out"] and area.sum() > 0:
        entry["thin"] = thin_walls(v, t, normal, area)
    else:
        entry["walls_skipped"] = True
    out.append(entry)
return {"objects": out, "mm_per_unit": MM, "warnings": warnings}
'''

EXPORT = _COLLECT + r'''
import struct, tempfile, zipfile
from xml.sax.saxutils import quoteattr

path = ARGS.get("path")
if not path:
    if not bpy.data.filepath:
        return {"error": "The .blend file is not saved, so give an absolute path ending in .3mf or .stl"}
    stem = objs[0].name if len(objs) == 1 else os.path.splitext(os.path.basename(bpy.data.filepath))[0]
    stem = "".join(c if c.isalnum() or c in " -_." else "_" for c in stem).strip(" .") or "model"
    path = os.path.join(os.path.dirname(bpy.data.filepath), stem + ".3mf")
path = os.path.expanduser(path)
kind = os.path.splitext(path)[1].lower()
if not os.path.isabs(path) or kind not in {".3mf", ".stl"}:
    return {"error": "path must be absolute and end in .3mf or .stl"}
if os.path.isdir(path):
    return {"error": f"{path} is a folder"}
if os.path.exists(path) and not ARGS.get("overwrite"):
    return {"error": f"{path} already exists. Pick another path, or pass overwrite=True if the user is fine replacing it"}

parts = []
for o in objs:
    v, t = triangles(o, dg)
    if len(t):
        parts.append((o.name, v, t))
    else:
        warnings.append(f"{o.name}: has no faces, left out")
if not parts:
    return {"error": "Nothing to export: the objects have no faces"}

report = []
for name, v, t in parts:
    entry = {"name": name, "triangles": len(t), "size": [round(float(s), 2) for s in v.max(axis=0) - v.min(axis=0)]}
    entry.update(edge_report(v, t))
    closed = not (entry["open_edges"] or entry["non_manifold_edges"] or entry["flipped_edges"])
    entry["inside_out"] = bool(closed and signed_volumes(v, t).sum() < 0)
    report.append(entry)

# Everything moves together, so the objects keep their arrangement.
origin = np.min([v.min(axis=0) for _, v, _ in parts], axis=0)
parts = [(name, v - origin, t) for name, v, t in parts]

def write_stl(f):
    f.write(b"Exported by MCP for Blender, millimetres".ljust(80, b" "))
    f.write(struct.pack("<I", sum(len(t) for _, _, t in parts)))
    record = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attr", "<u2")])
    for _, v, t in parts:
        data = np.zeros(len(t), dtype=record)
        corners = v[t]
        n = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        data["normal"] = n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        data["corners"] = corners
        f.write(data.tobytes())

def write_3mf(f):
    with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
            '</Types>')
        z.writestr("_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
            'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        with z.open("3D/3dmodel.model", "w", force_zip64=True) as m:
            put = lambda s: m.write(s.encode("utf-8"))
            put('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" '
                'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources>')
            for i, (name, v, t) in enumerate(parts, 1):
                put(f'<object id="{i}" type="model" name={quoteattr(name)}><mesh><vertices>')
                put("".join('<vertex x="%.5f" y="%.5f" z="%.5f"/>' % tuple(p) for p in v.tolist()))
                put("</vertices><triangles>")
                put("".join('<triangle v1="%d" v2="%d" v3="%d"/>' % tuple(c) for c in t.tolist()))
                put("</triangles></mesh></object>")
            put("</resources><build>")
            put("".join(f'<item objectid="{i}"/>' for i in range(1, len(parts) + 1)))
            put("</build></model>")

# Written beside the target and moved into place, so a failure leaves no half file.
folder = os.path.dirname(path)
os.makedirs(folder, exist_ok=True)
fd, temp = tempfile.mkstemp(suffix=kind, dir=folder)
try:
    with os.fdopen(fd, "wb") as f:
        (write_stl if kind == ".stl" else write_3mf)(f)
    os.chmod(temp, 0o644)
    os.replace(temp, path)
except BaseException:
    if os.path.exists(temp):
        os.remove(temp)
    raise
return {"path": path, "bytes": os.path.getsize(path), "objects": report, "mm_per_unit": MM, "warnings": warnings}
'''


def _size(size) -> str:
    return " x ".join(f"{s:g}" for s in size) + " mm"


def _mesh_problems(o: dict) -> list[str]:
    problems = []
    if o["open_edges"]:
        problems.append(f"not watertight: {o['open_edges']} open edges (holes or a surface with no thickness)")
    if o["non_manifold_edges"]:
        problems.append(f"{o['non_manifold_edges']} edges shared by more than two faces")
    if o["flipped_edges"]:
        problems.append(f"{o['flipped_edges']} edges between faces with opposite normals: recalculate normals")
    if o["inside_out"]:
        problems.append("inside out: flip all normals")
    return problems


def _scale_note(objects: list[dict], mm_per_unit: float) -> str:
    note = f"1 Blender unit = {mm_per_unit:g} mm."
    largest = max((max(o["size"]) for o in objects if "size" in o), default=0)
    if largest and (largest < 1 or largest > 2000):
        note += (f" The largest side is {largest:g} mm, which looks like the wrong unit: ask the user for the real "
                 "size, or pass mm_per_unit (1 if the model was made with 1 unit = 1 mm).")
    return note


def fits(size, bed) -> bool:
    """Whether a box stands on the bed as it is, or turned a quarter about Z."""
    x, y, z = size
    return z <= bed[2] and ((x <= bed[0] and y <= bed[1]) or (y <= bed[0] and x <= bed[1]))


def format_check(data: dict, bed, min_wall: float, overhang: float) -> str:
    objects = data["objects"]
    lines = [_scale_note(objects, data["mm_per_unit"])]
    for o in objects:
        if o.get("empty"):
            lines += ["", f"{o['name']}: PROBLEMS", "- has no faces"]
            continue
        problems = _mesh_problems(o)
        if not fits(o["size"], bed):
            problems.append(f"does not fit the {_size(bed)} build volume in this orientation")
        notes = []
        thin = o.get("thin")
        if thin:
            notes.append(f"walls under {min_wall:g} mm on about {thin['percent']:g}% of the surface, thinnest found "
                         f"{thin['thinnest']:g} mm near {tuple(thin['at'])} (world, Blender units)")
        if o.get("walls_skipped"):
            notes.append("wall thickness not checked: "
                         + ("fix the mesh first" if _mesh_problems(o) else "too many triangles"))
        if o["overhang_mm2"]:
            notes.append(f"{o['overhang_mm2']:g} mm2 overhangs more than {overhang:g} degrees from vertical: "
                         "supports or another orientation")
        if o["bed_contact_mm2"] < 1:
            notes.append("almost nothing flat touches the bed in this orientation")
        if o["shells"] > 1:
            notes.append(f"{o['shells']} separate shells" + (
                f", {o['negative_shells']} facing inward (a cavity, or flipped normals)"
                if o["negative_shells"] and not o["inside_out"] else ""))
        verdict = "PROBLEMS" if problems else "printable, with notes" if notes else "printable"
        lines += ["", f"{o['name']}: {verdict} | {_size(o['size'])} | {o['triangles']} triangles"
                  + ("" if _mesh_problems(o) else f" | {o['volume_cm3']:g} cm3")]
        lines += [f"- {p}" for p in problems + notes]
    lines += [""] if data["warnings"] else []
    lines += [f"Warning: {w}" for w in data["warnings"]]
    lines += ["", "Not checked: self-intersections. Wall thickness is sampled, so a tiny thin spot can be missed."]
    return "\n".join(lines)


def format_export(data: dict) -> str:
    objects = data["objects"]
    lines = [f"Exported {data['path']} ({data['bytes'] / 1e6:.2f} MB, millimetres). "
             + _scale_note(objects, data["mm_per_unit"])]
    for o in objects:
        lines.append(f"- {o['name']}: {_size(o['size'])}, {o['triangles']} triangles")
        lines += [f"  PROBLEM: {p}" for p in _mesh_problems(o)]
    if len(objects) > 1:
        lines.append("The STL holds them merged as one model." if data["path"].lower().endswith(".stl")
                     else "Each is a separate object in the 3MF.")
    lines += [f"Warning: {w}" for w in data["warnings"]]
    return "\n".join(lines)


def build_check(objects, mm_per_unit, min_wall_mm, overhang_deg) -> tuple[str, dict]:
    return CHECK, {"objects": objects, "mm_per_unit": mm_per_unit,
                   "min_wall_mm": min_wall_mm, "overhang_deg": overhang_deg}


def build_export(path, objects, mm_per_unit, overwrite) -> tuple[str, dict]:
    return EXPORT, {"path": path, "objects": objects, "mm_per_unit": mm_per_unit, "overwrite": overwrite}
