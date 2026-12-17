"""Add a humanoid skeleton and skin weights to a textured GLB.

Run inside Blender: blender -b -P rig_blender.py -- input.glb output.glb
Expects an upright biped facing front, arms held down or out (A or T pose).
Joints are estimated from cross-sections, so check them before animating.
"""

import sys

import bmesh
import bpy
from mathutils import Vector

source, target = sys.argv[sys.argv.index("--") + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=source)
bpy.context.view_layer.update()
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if not meshes:
    raise SystemExit("Sem malha no arquivo")
bpy.ops.object.select_all(action="DESELECT")
for o in meshes:
    o.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
if len(meshes) > 1:
    bpy.ops.object.join()
body = bpy.context.view_layer.objects.active
matrix = body.matrix_world.copy()
body.parent = None
body.matrix_world = matrix
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

# UV seams split vertices; welding them lets heat weighting cross the seams.
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.mesh.remove_doubles(threshold=1e-5)
bpy.ops.object.mode_set(mode="OBJECT")

points = [v.co.copy() for v in body.data.vertices]
floor = min(p.z for p in points)
height = max(p.z for p in points) - floor


def band(level, half=0.012):
    """Vertices in a thin horizontal slice, level as a fraction of height."""
    z = floor + level * height
    return [p for p in points if abs(p.z - z) < half * height]


hips = sorted(p.x for p in band(0.5, 0.06))
center_x = (hips[int(len(hips) * 0.02)] + hips[int(len(hips) * 0.98)]) / 2


def mean(selection, fallback):
    if not selection:
        return Vector(fallback)
    return sum(selection, Vector()) / len(selection)


def at(x, level, y=None):
    if y is None:
        middle = [p for p in band(level) if abs(p.x - center_x) < 0.08 * height]
        y = mean(middle, (0, 0, 0)).y
    return Vector((x, y, floor + level * height))


# Crotch: first height, going up, where the body fills the middle.
crotch = 0.47
for step in range(25, 60):
    if any(abs(p.x - center_x) < 0.012 * height for p in band(step / 100, 0.005)):
        crotch = min(0.55, max(0.4, step / 100))
        break


def leg(level, side):
    part = [p for p in band(level) if 0 < side * (p.x - center_x) < 0.22 * height]
    return mean(part, (center_x + side * 0.09 * height, 0, floor + level * height))


def arm_cluster(level, side):
    """The outermost cluster in a slice, if a gap separates it from the body."""
    part = sorted((p for p in band(level) if side * (p.x - center_x) > 0), key=lambda p: side * p.x)
    for i in range(len(part) - 1, 0, -1):
        if side * (part[i].x - part[i - 1].x) > 0.008 * height:
            boundary = side * (part[i].x + part[i - 1].x) / 2
            return mean(part[i:], (0, 0, 0)), boundary
    return None


shoulder_level = 0.79
joints = {}
for side, suffix in ((1, "L"), (-1, "R")):
    shoulder = at(center_x + side * 0.12 * height, shoulder_level)
    found = []
    gaps = []
    for step in range(72, 34, -2):
        cluster = arm_cluster(step / 100, side)
        if cluster is not None:
            found.append(cluster[0])
            gaps.append((floor + step / 100 * height, cluster[1]))
    if len(found) >= 5:
        hand_end = min(found, key=lambda p: p.z)
        direction = hand_end - shoulder
        wrist = shoulder + direction * 0.82
        elbow = shoulder + direction * 0.45
        near = lambda p: min(found, key=lambda q: abs(q.z - p.z))
        elbow = Vector((near(elbow).x, near(elbow).y, elbow.z))
        wrist = Vector((near(wrist).x, near(wrist).y, wrist.z))
    else:
        print(f"Braço {suffix} junto ao corpo: usando proporções padrão", flush=True)
        hand_end = at(center_x + side * 0.22 * height, 0.42)
        elbow = shoulder.lerp(hand_end, 0.45)
        wrist = shoulder.lerp(hand_end, 0.82)
    joints[suffix] = dict(shoulder=shoulder, elbow=elbow, wrist=wrist, hand=hand_end,
                          thigh=Vector((leg(crotch - 0.04, side).x, at(0, crotch).y, floor + (crotch + 0.02) * height)),
                          knee=leg(crotch * 0.55, side), ankle=leg(0.07, side), gaps=sorted(gaps))

armature = bpy.data.armatures.new("Armature")
rig = bpy.data.objects.new("Armature", armature)
bpy.context.scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")


def bone(name, head, tail, parent=None):
    new = armature.edit_bones.new(name)
    new.head, new.tail, new.parent = head, tail, parent
    return new


root = bone("hips", at(center_x, crotch + 0.02), at(center_x, 0.6))
spine = bone("spine", root.tail, at(center_x, 0.69), root)
chest = bone("chest", spine.tail, at(center_x, 0.81), spine)
neck = bone("neck", chest.tail, at(center_x, 0.86), chest)
bone("head", neck.tail, at(center_x, 0.99), neck)
for suffix, j in joints.items():
    clavicle = bone(f"shoulder_{suffix}", chest.tail.lerp(chest.head, 0.3), j["shoulder"], chest)
    upper = bone(f"upperarm_{suffix}", j["shoulder"], j["elbow"], clavicle)
    fore = bone(f"forearm_{suffix}", j["elbow"], j["wrist"], upper)
    bone(f"hand_{suffix}", j["wrist"], j["hand"] + (j["hand"] - j["wrist"]) * 0.3, fore)
    thigh = bone(f"thigh_{suffix}", j["thigh"], j["knee"], root)
    shin = bone(f"shin_{suffix}", j["knee"], j["ankle"], thigh)
    bone(f"foot_{suffix}", j["ankle"], Vector((j["ankle"].x, j["ankle"].y - 0.08 * height, floor + 0.015 * height)), shin)
bpy.ops.object.mode_set(mode="OBJECT")

# Bone heat fails on dense, pinched meshes. Compute it on a clean voxel copy of
# the body, then carry the weights back to the textured original.
proxy = body.copy()
proxy.data = body.data.copy()
bpy.context.scene.collection.objects.link(proxy)
remesh = proxy.modifiers.new("remesh", "REMESH")
remesh.mode, remesh.voxel_size = "VOXEL", height / 160
bpy.ops.object.select_all(action="DESELECT")
proxy.select_set(True)
bpy.context.view_layer.objects.active = proxy
bpy.ops.object.modifier_apply(modifier=remesh.name)
rig.select_set(True)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.parent_set(type="ARMATURE_AUTO")

for bone_data in armature.bones:
    body.vertex_groups.new(name=bone_data.name)
transfer = body.modifiers.new("weights", "DATA_TRANSFER")
transfer.object = proxy
transfer.use_vert_data = True
transfer.data_types_verts = {"VGROUP_WEIGHTS"}
transfer.vert_mapping = "POLYINTERP_NEAREST"
transfer.layers_vgroup_select_src = "ALL"
transfer.layers_vgroup_select_dst = "NAME"
bpy.ops.object.select_all(action="DESELECT")
body.select_set(True)
bpy.context.view_layer.objects.active = body
bpy.ops.object.modifier_apply(modifier=transfer.name)
bpy.data.objects.remove(proxy)
body.parent = rig
body.modifiers.new("Armature", "ARMATURE").object = rig

# Where an arm hangs beside the body, neither side may take the other's bones:
# otherwise moving a hand drags the thigh armour with it.
def boundary(gaps, z):
    for (z0, x0), (z1, x1) in zip(gaps, gaps[1:]):
        if z0 <= z <= z1:
            return x0 + (x1 - x0) * (z - z0) / max(z1 - z0, 1e-9)
    return min(gaps, key=lambda g: abs(g[0] - z))[1]


arm_bones = {side: [f"{part}_{side}" for part in ("upperarm", "forearm", "hand")] for side in joints}
every_arm = {name for names in arm_bones.values() for name in names}
allowed = []
for vertex in body.data.vertices:
    p, names = vertex.co, None
    for suffix, j in joints.items():
        sign, gaps = (1 if suffix == "L" else -1), j["gaps"]
        if len(gaps) >= 5 and sign * (p.x - center_x) > 0 and gaps[0][0] - 0.06 * height <= p.z <= gaps[-1][0]:
            if sign * p.x > boundary(gaps, p.z):
                names = set(arm_bones[suffix])
            else:
                names = {b.name for b in armature.bones} - every_arm
    allowed.append(names)
    if names is not None:
        for group in list(vertex.groups):
            if body.vertex_groups[group.group].name not in names:
                body.vertex_groups[group.group].remove([vertex.index])

# Bone heat can silently leave vertices unweighted; give those the nearest bone.
segments = [(b.name, b.head_local, b.tail_local) for b in armature.bones]
groups = {name: body.vertex_groups[name] for name, _, _ in segments}


def distance(p, a, b):
    t = max(0.0, min(1.0, (p - a).dot(b - a) / max((b - a).length_squared, 1e-9)))
    return (p - a.lerp(b, t)).length


loose = 0
for vertex in body.data.vertices:
    if sum(g.weight for g in vertex.groups) < 1e-4:
        loose += 1
        choices = [s for s in segments if allowed[vertex.index] is None or s[0] in allowed[vertex.index]]
        nearest = min(choices, key=lambda s: distance(vertex.co, s[1], s[2]))[0]
        groups[nearest].add([vertex.index], 1.0, "REPLACE")
if loose > len(body.data.vertices) * 0.2:
    raise SystemExit("O Blender não conseguiu calcular os pesos desta malha; o esqueleto não foi salvo")
if loose:
    print(f"{loose} vértices sem peso automático ligados ao osso mais próximo", flush=True)

bpy.context.view_layer.objects.active = body
bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)

# Generated meshes often fuse a hand to the hip. The few triangles bridging an
# arm and the body are detached and follow one side, instead of stretching.
def side_of(weights):
    """Which arm mostly drives a vertex, or None for the body."""
    for suffix, names in arm_bones.items():
        if sum(w for index, w in weights.items() if body.vertex_groups[index].name in names) > 0.5:
            return suffix
    return None


top = max((j["gaps"][-1][0] for j in joints.values() if j["gaps"]), default=floor) - 0.06 * height
bm = bmesh.new()
bm.from_mesh(body.data)
layer = bm.verts.layers.deform.verify()
sides = {v: side_of(dict(v[layer].items())) for v in bm.verts}
mixed = [f for f in bm.faces if len({sides[v] for v in f.verts}) > 1 and all(v.co.z < top for v in f.verts)]
for face in mixed:
    owners = [sides[v] for v in face.verts]
    majority = max(owners, key=owners.count)
    donor = dict(next(v for v in face.verts if sides[v] == majority)[layer].items())
    copies = [bm.verts.new(v.co, v) for v in face.verts]
    for copy in copies:
        copy[layer].clear()
        for index, weight in donor.items():
            copy[layer][index] = weight
    new_face = bm.faces.new(copies, face)
    for old, new in zip(face.loops, new_face.loops):
        new.copy_from(old)
bmesh.ops.delete(bm, geom=mixed, context="FACES")
bm.to_mesh(body.data)
bm.free()
if mixed:
    print(f"{len(mixed)} triângulos entre braço e corpo descolados", flush=True)

# glTF allows four influences per vertex.
bpy.context.view_layer.objects.active = body
bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
bpy.ops.export_scene.gltf(filepath=target, export_format="GLB", export_yup=True)
print(f"Rig salvo: {target}", flush=True)
