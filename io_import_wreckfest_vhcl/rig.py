# -*- coding: utf-8 -*-
"""Pivôs, hierarquia, rodas e deformação (vértice -> tetraedro) do Wreckfest."""
import math
import re
from collections import defaultdict

import bpy
from mathutils import Matrix, Vector

# Lista lida do Wreckfest.exe (rotina em ~0x6CF2E0): estas peças são rígidas.
RIGID_PREFIXES = ("tire_", "wheelhub_", "brakedisc_", "solidbody")
_JOINT_RE = re.compile(r"^(.*)_joint_(\d+)$")


def matrix_from_values(m):
    return Matrix(((m[0], m[4], m[8], m[12]), (m[1], m[5], m[9], m[13]),
                   (m[2], m[6], m[10], m[14]), (m[3], m[7], m[11], m[15])))


def body_context(parsed, blender_matrix):
    """Juntas e lattice de deformação (normalmente vêm do body.vhcl)."""
    joints = defaultdict(list)
    for dummy in parsed.get("global_dummies", []):
        match = _JOINT_RE.match(dummy["name"])
        if match:
            joints[match.group(1).casefold()].append(
                (int(match.group(2)), matrix_from_values(blender_matrix(dummy["matrix"]))))
    nodes = [Vector((n[0], n[2], n[1])) for n in parsed.get("deformation_nodes", [])]
    return {"joints": dict(joints), "nodes": nodes,
            "tetras": list(parsed.get("deformation_tetrahedra", [])),
            "cache": {}, "armature": None, "skinned": 0, "skipped": []}


def _pivot_for(name, joints):
    items = sorted(joints.get(name, []), key=lambda item: item[0])
    if not items or name.startswith(RIGID_PREFIXES) or name == "body":
        return None
    if name.startswith("steering_wheel"):
        return items[0][1].copy()          # posição e inclinação da coluna
    points = [m.to_translation() for _, m in items]
    ys = [p.y for p in points]
    if name.startswith("door_") or name == "trunklid":
        points = [p for p in points if p.y >= max(ys) - 0.15]   # dobradiça na frente
    elif name == "hood":
        points = [p for p in points if p.y <= min(ys) + 0.15]   # dobradiça junto ao para-brisa
    return Matrix.Translation(sum(points, Vector()) / len(points))


def apply_pivots(parsed, context):
    """Move a origem de cada peça para a junta, sem mover a geometria."""
    for model in parsed["models"]:
        pivot = _pivot_for(model["name"].casefold(), context["joints"])
        if pivot is None:
            continue
        offset = pivot.inverted() @ matrix_from_values(model["matrix_blender"])
        rotation = offset.to_3x3()
        for batch in model["render_batches"]:
            batch["local_positions"] = [tuple(offset @ Vector(p)) for p in batch["local_positions"]]
            batch["local_normals"] = [tuple(rotation @ Vector(n)) for n in batch["local_normals"]]
        for dummy in model.get("dummies", []):
            local = offset @ matrix_from_values(_swap(dummy["matrix"]))
            dummy["matrix"] = _swap(tuple(local[r][c] for c in range(4) for r in range(4)))
        model["matrix_blender"] = tuple(pivot[r][c] for c in range(4) for r in range(4))


def _swap(values):
    order = (0, 2, 1, 3)
    return tuple(values[order[c] * 4 + order[r]] for c in range(4) for r in range(4))


def _tetra_frame(context, index):
    frame = context["cache"].get(index)
    if frame is None:
        ids = context["tetras"][index]
        a, b, c, d = (context["nodes"][i] for i in ids)
        basis = Matrix((b - a, c - a, d - a)).transposed()
        inverse = basis.inverted() if abs(basis.determinant()) > 1e-12 else None
        frame = context["cache"][index] = (ids, a, inverse)
    return frame


def _armature(context, root, collection):
    if context["armature"] is not None:
        return context["armature"]
    data = bpy.data.armatures.new("WF_DeformRig")
    obj = bpy.data.objects.new("WF_DeformRig", data)
    collection.objects.link(obj)
    obj.parent = root
    view_layer = bpy.context.view_layer
    previous = view_layer.objects.active
    view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode='EDIT')
    base = data.edit_bones.new("deform_root")
    base.head, base.tail = (0.0, 0.0, 0.0), (0.0, 0.0, 0.1)
    for index, node in enumerate(context["nodes"]):
        bone = data.edit_bones.new("DN_%03d" % index)
        bone.head, bone.tail = node, node + Vector((0.0, 0.0, 0.04))
        bone.parent = base
    bpy.ops.object.mode_set(mode='OBJECT')
    view_layer.objects.active = previous
    data.display_type = 'WIRE'
    obj["vhcl_note"] = "Um osso por nó da lattice de deformação do VHCL"
    context["armature"] = obj
    return obj


def skin_mesh(obj, model_name, batches, world, context, root, collection):
    """Pesos baricêntricos (máx. 4 ossos por vértice, compatível com glTF)."""
    if not context["nodes"] or model_name.casefold().startswith(RIGID_PREFIXES):
        return
    tetras = [t for batch in batches for t in batch["tetra"]]
    if len(tetras) != len(obj.data.vertices) or not tetras:
        return
    weights, errors = [], []
    for vertex, index in zip(obj.data.vertices, tetras):
        if not 0 <= index < len(context["tetras"]):
            context["skipped"].append(obj.name)
            return
        ids, origin, inverse = _tetra_frame(context, index)
        if inverse is None:
            bary = (0.25,) * 4
        else:
            u, v, w = inverse @ (world @ vertex.co - origin)
            bary = (1.0 - u - v - w, u, v, w)
        errors.append(min(bary))
        positive = [max(0.0, value) for value in bary]
        total = sum(positive) or 1.0
        weights.append([(node, value / total) for node, value in zip(ids, positive)])
    errors.sort()
    if errors[len(errors) // 2] < -1.0:    # índices não pertencem a esta lattice
        context["skipped"].append(obj.name)
        return
    armature = _armature(context, root, collection)
    grouped = defaultdict(list)
    for vertex_index, items in enumerate(weights):
        for node, value in items:
            if value > 0.001:
                grouped[(node, round(value, 3))].append(vertex_index)
    groups = {}
    for (node, value), indices in grouped.items():
        group = groups.get(node)
        if group is None:
            group = groups[node] = obj.vertex_groups.new(name="DN_%03d" % node)
        group.add(indices, value, 'REPLACE')
    modifier = obj.modifiers.new("WF_Deform", 'ARMATURE')
    modifier.object = armature
    context["skinned"] += 1


def _parent_name(name):
    if name in ("body", "solidbody"):
        return None
    for side in ("l", "r"):
        if name != "door_" + side and (name.startswith("door_%s_" % side) or
                                       name in ("window_%s_chrome" % side, "sidemirror_" + side)):
            return "door_" + side
        if name.startswith("fender_%s_" % side):
            return "fender_" + side
    if name.startswith("engine_radiator_"):
        return "engine_radiator"
    if name == "engine_tank1_hose":
        return "engine_tank1"
    if name.startswith("engine_") and name != "engine_radiator" and not name.startswith("engine_tank"):
        return "engine"
    return "body"


def fill_missing_wheels(root, track_front=None, track_rear=None):
    """Copia (mesh compartilhada) um pneu existente para cantos sem arquivo próprio."""
    found = {obj["vhcl_model_name"].casefold(): obj for obj in root.children
             if obj.type == 'EMPTY' and "vhcl_model_name" in obj and "vhcl_dummy_name" not in obj}
    real = {c: found["tire_" + c] for c in ("fl", "fr", "rl", "rr") if "tire_" + c in found}
    for corner in ("fl", "fr", "rl", "rr"):
        disc = found.get("brakedisc_" + corner)
        if corner in real or disc is None or not real:
            continue
        # prioridade: mesmo eixo, depois mesmo lado
        key = min(real, key=lambda c: (c[0] != corner[0], c[1] != corner[1]))
        donor = real[key]
        position = disc.matrix_basis.to_translation()
        track = track_front if corner[0] == "f" else track_rear
        width = track or abs(donor.matrix_basis.to_translation().x) or abs(position.x)
        if key[0] == corner[0]:      # mesmo eixo: mantém altura e avanço simétricos
            position = donor.matrix_basis.to_translation()
        position.x = -width if corner[1] == "l" else width
        turn = Matrix.Rotation(math.pi if corner[1] != key[1] else 0.0, 4, 'Z')   # aro para fora
        copies = []
        for source in [donor] + list(donor.children):
            copy = source.copy()
            copy.name = source.name.replace("tire_" + key, "tire_" + corner) + "_copia"
            for collection in source.users_collection:
                collection.objects.link(copy)
            copies.append(copy)
        copies[0].matrix_basis = Matrix.Translation(position) @ turn @ donor.matrix_basis.to_3x3().to_4x4()
        copies[0]["vhcl_model_name"] = "tire_" + corner
        copies[0]["vhcl_copied_from"] = "tire_" + key
        for copy in copies[1:]:
            copy.parent = copies[0]


def build_hierarchy(root, collection, track_front=None, track_rear=None):
    """Chamado uma vez, depois de todas as peças. Preserva as posições no mundo."""
    fill_missing_wheels(root, track_front, track_rear)
    children = list(root.children)
    world = {obj: obj.matrix_basis.copy() for obj in children}
    components = {}
    for obj in children:
        if obj.type == 'EMPTY' and "vhcl_model_name" in obj and "vhcl_dummy_name" not in obj:
            components.setdefault(obj["vhcl_model_name"].casefold(), obj)
    parent_of = {}

    for corner in ("fl", "fr", "rl", "rr"):
        disc = components.get("brakedisc_" + corner)
        tire = components.get("tire_" + corner)
        placed = tire is not None and tire.matrix_basis.to_translation().length >= 0.05
        source = tire if placed else (disc or tire)
        if source is None:
            continue
        position = world[source].to_translation()
        track = track_front if corner[0] == "f" else track_rear
        if track and not placed:
            position.x = -track if corner[1] == "l" else track
        wheel = bpy.data.objects.new("WF_Wheel_" + corner.upper(), None)
        wheel.empty_display_type, wheel.empty_display_size = 'CIRCLE', 0.35
        collection.objects.link(wheel)
        wheel.parent = root
        world[wheel] = wheel.matrix_basis = Matrix.Translation(position)
        # Pneu modelado na origem: leva até o cubo.
        if tire is not None and world[tire].to_translation().length < 0.05:
            world[tire] = Matrix.Translation(position) @ world[tire]
        for name in ("brakedisc_", "wheelhub_", "tire_"):
            part = components.get(name + corner)
            if part is not None:
                parent_of[part] = wheel

    for name, obj in components.items():
        if obj not in parent_of:
            target = components.get(_parent_name(name))
            if target is None and _parent_name(name) is not None:
                target = components.get("body")
            if target is not None and target is not obj:
                parent_of[obj] = target
    for obj in children:     # juntas e emissores acompanham a peça
        if "vhcl_dummy_name" in obj:
            match = re.match(r"^(.*?)_(?:joint|emitter)(?:_\d+)?$", obj["vhcl_dummy_name"])
            if match and match.group(1).casefold() in components:
                parent_of[obj] = components[match.group(1).casefold()]

    for obj, parent in parent_of.items():
        obj.parent = parent
        obj.matrix_parent_inverse = Matrix.Identity(4)
    for obj in world:
        parent = parent_of.get(obj)
        obj.matrix_basis = world[parent].inverted() @ world[obj] if parent else world[obj]
