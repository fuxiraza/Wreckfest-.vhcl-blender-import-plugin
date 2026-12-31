# -*- coding: utf-8 -*-
"""Wreckfest VHCL Vehicle Importer.

File > Import:
- Wreckfest Vehicle (.vhcl): imports a single VHCL.
- Wreckfest Vehicle Folder: reads VHCM/VVPM metadata, chooses one variant per
  visual-part slot and assembles the vehicle from the VHCL files in a folder.

Texture support: BMAP embedded DDS, BC1-BC5 and uncompressed DDS are decoded
internally; BC6H/BC7 can use the optional texture2ddecoder package.
"""

bl_info = {
    "name": "Wreckfest VHCL Vehicle Importer",
    "author": "Projeto Wreckfest VHCL",
    "version": (1, 5, 1),
    "blender": (3, 6, 0),
    "location": "File > Import > Wreckfest Vehicle (.vhcl) / Wreckfest Vehicle Folder",
    "description": "Importa veículos Wreckfest com peças, LODs, materiais, BMAP, dummies e colisões",
    "category": "Import-Export",
}

import json
import os
import re
import traceback
from array import array
from collections import defaultdict

import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ImportHelper
from mathutils import Matrix

_previous_vhcl_module = globals().get("vhcl_format")
import importlib
import sys as _sys
# Atualização sem reiniciar o Blender: recarrega submódulos antigos em cache
# (dependências primeiro) antes dos imports abaixo.
for _name in ("schema8", "meta_format", "vhcl_format", "bmap_texture", "rig"):
    _mod = _sys.modules.get(__name__ + "." + _name)
    if _mod is not None:
        importlib.reload(_mod)
from . import meta_format, vhcl_format, bmap_texture, rig
if _previous_vhcl_module is not None:
    import importlib
    vhcl_format = importlib.reload(vhcl_format)
    meta_format = importlib.reload(meta_format)
    bmap_texture = importlib.reload(bmap_texture)
    rig = importlib.reload(rig)

_LOD_RE = re.compile(r"_lod([0-9]+)$", re.IGNORECASE)
_LOG = "[Wreckfest VHCL]"


# --------------------------------------------------------------------------- LOD
def _lod_number(mesh_name):
    match = _LOD_RE.search(mesh_name)
    return int(match.group(1)) if match else 0


def _lod_family_name(mesh_name):
    return _LOD_RE.sub("", mesh_name)


def _select_lod_groups(groups, lod_option):
    """Select one LOD per mesh family; ties prefer the more detailed LOD."""
    if lod_option == 'ALL':
        return list(groups.items())
    target = int(lod_option[-1])
    families = defaultdict(list)
    for (model_index, mesh_name), batches in groups.items():
        families[(model_index, _lod_family_name(mesh_name))].append(
            (_lod_number(mesh_name), (model_index, mesh_name), batches))
    selected = []
    for candidates in families.values():
        _, key, batches = min(candidates,
            key=lambda item: (abs(item[0] - target), 0 if item[0] <= target else 1, item[0]))
        selected.append((key, batches))
    return selected


# ----------------------------------------------------------------------- helpers
def _matrix_from_vhcl(values):
    m = values
    return Matrix(((m[0], m[4], m[8], m[12]),
                   (m[1], m[5], m[9], m[13]),
                   (m[2], m[6], m[10], m[14]),
                   (m[3], m[7], m[11], m[15])))


def _source_vector_to_blender(values):
    return (float(values[0]), float(values[2]), float(values[1]))


def _make_collection(parent, name):
    collection = bpy.data.collections.new(name)
    parent.children.link(collection)
    return collection


def _link_object(collection, obj):
    collection.objects.link(obj)
    return obj


def _new_empty(collection, name, display='PLAIN_AXES', size=0.12):
    obj = bpy.data.objects.new(name, None)
    obj.empty_display_type = display
    obj.empty_display_size = size
    _link_object(collection, obj)
    return obj


def _parent_keep_local(obj, parent):
    obj.parent = parent
    obj.matrix_parent_inverse = Matrix.Identity(4)
    obj.matrix_basis = Matrix.Identity(4)


class _Options:
    def __init__(self, op):
        self.lod = op.lod
        self.hinge_pivots = op.hinge_pivots
        self.build_hierarchy = op.build_hierarchy
        self.skinning = op.skinning
        self.import_dummies = op.import_dummies
        self.import_collision = op.import_collision
        self.create_components = op.create_components
        self.import_materials = op.import_materials
        self.import_normals = op.import_normals
        self.experimental_normals = op.experimental_normals
        self.box_mode = op.box_mode
        self.import_textures = op.import_textures
        self.texture_max_size = int(op.texture_max_size)
        self.pack_textures = op.pack_textures
        self.texture_search_root = bpy.path.abspath(op.texture_search_root) if op.texture_search_root else ""
        self.show_material_preview = bool(op.show_material_preview)


def _material_cache_key(batch):
    textures = tuple((int(item.get("type", 0)), str(item.get("path", ""))) for item in batch.get("textures", []))
    params = tuple(round(float(v), 7) for v in batch.get("material_parameters", ()))
    return (str(batch.get("material") or "wf_empty"), int(batch.get("shader_id", 0)),
            int(batch.get("material_priority", 0)), params, textures)


def _find_socket(node, names):
    for name in names:
        socket = node.inputs.get(name)
        if socket is not None:
            return socket
    return None


def _new_image_node(nodes, image, label, location):
    node = nodes.new("ShaderNodeTexImage")
    node.image = image
    node.label = label
    node.location = location
    node.interpolation = 'Linear'
    return node


def _build_material_nodes(material, batch, texture_resolver):
    """Build a Principled graph from Wreckfest texture suffixes.

    Known suffixes: _c/_cN (albedo), _ao_c (AO), _n (normal), _s (metal/rough/spec),
    _ns (packed normal/AO/roughness in WF1), _nr (packed WF2), _dp (height).
    """
    material.use_nodes = True
    tree = material.node_tree
    nodes, links = tree.nodes, tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (760, 80)
    principled = nodes.new("ShaderNodeBsdfPrincipled")
    principled.location = (470, 80)
    links.new(principled.outputs.get("BSDF"), output.inputs.get("Surface"))

    params = tuple(batch.get("material_parameters", ()))
    if len(params) >= 2:
        gloss = max(0.0, min(1.0, float(params[1])))
        roughness = _find_socket(principled, ("Roughness",))
        if roughness is not None:
            roughness.default_value = 1.0 - gloss
    if params:
        spec_socket = _find_socket(principled, ("Specular IOR Level", "Specular"))
        if spec_socket is not None:
            spec_socket.default_value = max(0.0, min(1.0, float(params[0])))

    role_images = {}
    extra_images = []
    inferred_texture_paths = []
    seen_image_roles = set()
    source_material_name = str(batch.get("material") or "")
    shader_tag = source_material_name.rsplit("#", 1)[-1].strip().casefold() if "#" in source_material_name else ""

    def add_texture(path, texture_type=0, inferred=False):
        # empty.bmap is a game-side placeholder, not an image; ignore it for every shader.
        if os.path.basename(str(path)).casefold() in ("empty.bmap", "empty"):
            return None
        role = bmap_texture.texture_role(path)
        semantic = role if role != "unknown" else "misc"
        image = texture_resolver.load(path, semantic, bpy) if texture_resolver else None
        if image is None:
            return None
        entry = (image, path, int(texture_type))
        image_source = str(image.get("wreckfest_source_bmap", path)).casefold()
        dedupe_key = (role, image_source)
        if dedupe_key in seen_image_roles:
            if inferred:
                inferred_texture_paths.append(path)
            return role
        seen_image_roles.add(dedupe_key)
        if role == "unknown":
            extra_images.append(entry)
        elif role not in role_images:
            role_images[role] = entry
        else:
            extra_images.append(entry)
        if inferred:
            inferred_texture_paths.append(path)
        return role

    explicit_colors = []
    for texture in batch.get("textures", []):
        path = str(texture.get("path", ""))
        role = bmap_texture.texture_role(path)
        add_texture(path, texture.get("type", 0), inferred=False)
        if role == "color":
            explicit_colors.append(path)

    # #car_body normally samples the vehicle's skin texture rather than a normal
    # material bitmap. The VHCL often contains an empty.bmap placeholder; use
    # skin01_c5 as a useful default preview when the actual skin files are present.
    if shader_tag == "car_body" and texture_resolver is not None and "color" not in role_images:
        for skin_path in texture_resolver.vehicle_skin_paths():
            add_texture(skin_path, -2, inferred=True)
        # In many vehicles the AO map is named skin_ao_c (without the 01 suffix).
        ao_skin = texture_resolver.resolve("skin_ao_c.bmap")
        if ao_skin and "ao" not in role_images:
            add_texture(ao_skin, -2, inferred=True)

    # Many WF1 VHCL materials only reference *_c / *_c5 in TXTR. Their
    # *_n, *_s, *_ns and *_ao_c companions live next to the albedo but are not
    # necessarily repeated in the material's TXTR list. Discover them by name.
    if texture_resolver is not None:
        for color_path in explicit_colors:
            for _suffix, companion_path in texture_resolver.companion_paths(color_path):
                companion_role = bmap_texture.texture_role(companion_path)
                if companion_role in role_images:
                    continue
                add_texture(companion_path, -1, inferred=True)

    image_nodes = {}
    node_index = 0
    for role, (image, path, tex_type) in role_images.items():
        node = _new_image_node(nodes, image, "{} | {}".format(role, os.path.basename(path)),
                               (-520, 430 - node_index * 230))
        node["wreckfest_texture_type"] = tex_type
        image_nodes[role] = node
        node_index += 1
    # Unclassified maps (for example *_ns variants) are still loaded and kept
    # as image nodes so no source texture reference is silently discarded.
    for image, path, tex_type in extra_images:
        node = _new_image_node(nodes, image, "misc | {}".format(os.path.basename(path)),
                               (-520, 430 - node_index * 230))
        node["wreckfest_texture_type"] = tex_type
        node["wreckfest_texture_role"] = "unclassified"
        node_index += 1

    # IMPORTANT: Image Texture nodes default to Generated coordinates when the
    # Vector socket is unconnected. VHCL meshes contain an explicit UVMap, so
    # connect it to every image node or textures will not line up with the mesh.
    if image_nodes or extra_images:
        uv_node = nodes.new("ShaderNodeUVMap")
        uv_node.uv_map = "UVMap"
        uv_node.label = "Wreckfest UVMap"
        uv_node.location = (-760, 700)
        for node in nodes:
            if node.type == 'TEX_IMAGE' and node.inputs.get("Vector") is not None:
                links.new(uv_node.outputs.get("UV"), node.inputs.get("Vector"))

    color_node = image_nodes.get("color")
    ao_node = image_nodes.get("ao")
    packed_nr = image_nodes.get("normal_rough_ao")
    normal_node = image_nodes.get("normal")
    packed_ao_output = None

    if packed_nr:
        split = nodes.new("ShaderNodeSeparateColor")
        split.mode = 'RGB'
        split.location = (-220, 150)
        links.new(packed_nr.outputs.get("Color"), split.inputs["Color"])
        packed_ao_output = split.outputs["Blue"]

        # _nr stores tangent-space X/Y in R/G; reconstruct positive Z.
        def math_binary(operation, left, right, location):
            node = nodes.new("ShaderNodeMath")
            node.operation = operation
            node.location = location
            if hasattr(left, "node"):
                links.new(left, node.inputs[0])
            else:
                node.inputs[0].default_value = left
            if hasattr(right, "node"):
                links.new(right, node.inputs[1])
            else:
                node.inputs[1].default_value = right
            return node.outputs[0]

        rx = math_binary('MULTIPLY', split.outputs["Red"], 2.0, (-30, -100))
        nx = math_binary('SUBTRACT', rx, 1.0, (100, -100))
        gy = math_binary('MULTIPLY', split.outputs["Green"], 2.0, (-30, -230))
        ny = math_binary('SUBTRACT', gy, 1.0, (100, -230))
        xx = math_binary('MULTIPLY', nx, nx, (230, -100))
        yy = math_binary('MULTIPLY', ny, ny, (230, -230))
        xy = math_binary('ADD', xx, yy, (360, -160))
        remain = math_binary('SUBTRACT', 1.0, xy, (490, -160))
        positive = math_binary('MAXIMUM', remain, 0.0, (620, -160))
        z = nodes.new("ShaderNodeMath")
        z.operation = 'SQRT'
        z.location = (750, -160)
        links.new(positive, z.inputs[0])
        z_encoded = math_binary('MULTIPLY_ADD', z.outputs[0], 0.5, (880, -160))
        # Set MULTIPLY_ADD's addend to 0.5 (0.5 * z + 0.5).
        z_node = z_encoded.node
        z_node.inputs[2].default_value = 0.5
        combine = nodes.new("ShaderNodeCombineColor")
        combine.mode = 'RGB'
        combine.location = (1030, -40)
        links.new(split.outputs["Red"], combine.inputs["Red"])
        links.new(split.outputs["Green"], combine.inputs["Green"])
        links.new(z_encoded, combine.inputs["Blue"])
        normal_map = nodes.new("ShaderNodeNormalMap")
        normal_map.location = (1220, -40)
        links.new(combine.outputs.get("Color"), normal_map.inputs.get("Color"))
        normal_socket = _find_socket(principled, ("Normal",))
        if normal_socket:
            links.new(normal_map.outputs.get("Normal"), normal_socket)
        rough_socket = _find_socket(principled, ("Roughness",))
        if rough_socket:
            links.new(packed_nr.outputs.get("Alpha"), rough_socket)

    elif normal_node:
        normal_map = nodes.new("ShaderNodeNormalMap")
        normal_map.location = (190, -120)
        links.new(normal_node.outputs.get("Color"), normal_map.inputs.get("Color"))
        normal_socket = _find_socket(principled, ("Normal",))
        if normal_socket:
            links.new(normal_map.outputs.get("Normal"), normal_socket)

    base_color = _find_socket(principled, ("Base Color",))
    ao_output = packed_ao_output or (ao_node.outputs.get("Color") if ao_node else None)
    if color_node and base_color and ao_output:
        multiply = nodes.new("ShaderNodeMixRGB")
        multiply.blend_type = 'MULTIPLY'
        multiply.inputs[0].default_value = 1.0
        multiply.location = (190, 260)
        links.new(color_node.outputs.get("Color"), multiply.inputs[1])
        links.new(ao_output, multiply.inputs[2])
        links.new(multiply.outputs[0], base_color)
    elif color_node and base_color:
        links.new(color_node.outputs.get("Color"), base_color)
    alpha_socket = _find_socket(principled, ("Alpha",))
    if color_node and alpha_socket:
        links.new(color_node.outputs.get("Alpha"), alpha_socket)
        if color_node.image and color_node.image.get("wreckfest_has_alpha", False):
            try:
                if bpy.app.version >= (4, 2, 0):
                    material.surface_render_method = 'DITHERED'
                elif hasattr(material, "blend_method"):
                    material.blend_method = 'HASHED'
            except Exception:
                pass

    # Wreckfest *_s maps are M/R/S: R=metalness, G=roughness, B=specular.
    spec_node = image_nodes.get("specular")
    if spec_node:
        separate_mrs = nodes.new("ShaderNodeSeparateColor")
        separate_mrs.mode = 'RGB'
        separate_mrs.location = (0, -520)
        links.new(spec_node.outputs.get("Color"), separate_mrs.inputs["Color"])
        metallic_socket = _find_socket(principled, ("Metallic",))
        rough_socket = _find_socket(principled, ("Roughness",))
        spec_socket = _find_socket(principled, ("Specular IOR Level", "Specular"))
        if metallic_socket:
            links.new(separate_mrs.outputs["Red"], metallic_socket)
        if rough_socket:
            links.new(separate_mrs.outputs["Green"], rough_socket)
        if spec_socket:
            links.new(separate_mrs.outputs["Blue"], spec_socket)

    emission_node = image_nodes.get("emission")
    if emission_node or (shader_tag == "car_lights" and color_node):
        source_node = emission_node or color_node
        emission_socket = _find_socket(principled, ("Emission Color", "Emission"))
        if emission_socket:
            links.new(source_node.outputs.get("Color"), emission_socket)
            strength = _find_socket(principled, ("Emission Strength",))
            if strength:
                strength.default_value = 1.0

    height_node = image_nodes.get("height")
    if height_node:
        bump = nodes.new("ShaderNodeBump")
        bump.location = (230, -360)
        bump.inputs["Strength"].default_value = 0.12
        bump.inputs["Distance"].default_value = 0.025
        links.new(height_node.outputs.get("Color"), bump.inputs["Height"])
        normal_socket = _find_socket(principled, ("Normal",))
        if normal_socket:
            current_normal = normal_socket.links[0].from_socket if normal_socket.is_linked else None
            if current_normal:
                links.new(current_normal, bump.inputs["Normal"])
            links.new(bump.outputs.get("Normal"), normal_socket)

    material.diffuse_color = (0.62, 0.62, 0.62, 1.0)
    return inferred_texture_paths


def _create_material(batch, material_cache, import_materials=True, texture_resolver=None):
    source_name = (batch.get("material") or "wf_empty").strip() or "wf_empty"
    cache_key = _material_cache_key(batch)
    cached = material_cache.get(cache_key)
    if cached is not None:
        return cached
    # Avoid reusing a scene material with the same display name but different texture bindings.
    material = bpy.data.materials.new(name="WF_{}".format(source_name[:54]))
    material.diffuse_color = (0.62, 0.62, 0.62, 1.0)
    inferred_texture_paths = []
    # A texture import necessarily needs a node-based material even when the
    # generic material-parameter checkbox is disabled.
    if import_materials or texture_resolver is not None:
        material.use_nodes = True
        if texture_resolver is not None:
            inferred_texture_paths = _build_material_nodes(material, batch, texture_resolver)
        else:
            principled = next((n for n in material.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
            if principled:
                principled.inputs['Base Color'].default_value = (0.62, 0.62, 0.62, 1.0)
                principled.inputs['Roughness'].default_value = 0.72
    material["vhcl_material_name"] = source_name
    material["vhcl_shader_id"] = int(batch.get("shader_id", 0))
    material["vhcl_priority"] = int(batch.get("material_priority", 0))
    material["vhcl_textures"] = json.dumps(batch.get("textures", []), ensure_ascii=False)
    image_nodes = [node for node in material.node_tree.nodes if node.type == 'TEX_IMAGE'] if material.use_nodes else []
    material["vhcl_texture_image_count"] = len(image_nodes)
    material["vhcl_texture_image_names"] = json.dumps(
        [node.image.name for node in image_nodes if node.image], ensure_ascii=False)
    material["vhcl_texture_roles_connected"] = json.dumps(
        [node.label.split(" | ", 1)[0] for node in image_nodes], ensure_ascii=False)
    material["vhcl_has_uv_mapping"] = any(
        node.type == 'UVMAP' and node.uv_map == "UVMap" for node in material.node_tree.nodes
    ) if material.use_nodes else False
    if inferred_texture_paths:
        material["vhcl_inferred_textures"] = json.dumps(inferred_texture_paths, ensure_ascii=False)
    if material.use_nodes:
        material["vhcl_has_color_texture"] = any(
            node.type == 'TEX_IMAGE' and node.label.casefold().startswith("color | ")
            for node in material.node_tree.nodes
        )
    params = batch.get("material_parameters", ())
    if params: material["vhcl_parameters"] = [float(v) for v in params]
    material_cache[cache_key] = material
    return material


def _set_all_smooth(mesh_data):
    count = len(mesh_data.polygons)
    try: mesh_data.polygons.foreach_set("use_smooth", [True] * count)
    except Exception:
        for polygon in mesh_data.polygons: polygon.use_smooth = True


def _store_normal_attribute(mesh_data, normals):
    attr = mesh_data.attributes.get("vhcl_vertex_normal")
    if attr is None:
        attr = mesh_data.attributes.new(name="vhcl_vertex_normal", type='FLOAT_VECTOR', domain='POINT')
    flat = array('f')
    for normal in normals: flat.extend(normal)
    attr.data.foreach_set("vector", flat)


def _apply_normals(mesh_data, vertex_normals, opts):
    _set_all_smooth(mesh_data)
    if len(vertex_normals) != len(mesh_data.vertices):
        mesh_data["vhcl_normals_mode"] = "automatic; source normal count mismatch"
        return
    try: _store_normal_attribute(mesh_data, vertex_normals)
    except Exception as exc: print("{} Could not store source normals: {}".format(_LOG, exc))
    allow_custom = bpy.app.version < (5, 1, 0) or opts.experimental_normals
    if not allow_custom:
        mesh_data["vhcl_normals_mode"] = "POINT_ATTRIBUTE; smooth shading (custom split normals disabled on Blender 5.1+)"
        return
    try:
        if hasattr(mesh_data, "use_auto_smooth"): mesh_data.use_auto_smooth = True
        mesh_data.normals_split_custom_set([vertex_normals[loop.vertex_index] for loop in mesh_data.loops])
        mesh_data["vhcl_normals_mode"] = "custom_split_normals"
    except Exception as exc:
        print("{} Custom normals rejected: {}".format(_LOG, exc))
        mesh_data["vhcl_normals_mode"] = "automatic_fallback"


def _create_group_mesh(model, mesh_name, batches, collection, component_obj,
                       material_cache, opts, texture_resolver=None, prefix=""):
    vertices, faces = [], []
    vertex_normals, vertex_uvs = [], []
    face_material_indices = []
    batch_manifest = []
    materials_for_object, material_indices = [], {}
    degenerate_total = 0
    for batch in batches:
        local_positions = batch["local_positions"] if component_obj is not None else batch["positions"]
        local_normals = batch["local_normals"] if component_obj is not None else batch["normals"]
        if len(local_positions) != len(batch["local_positions"]):
            raise vhcl_format.VHCLFormatError("Vehicle-space geometry was not calculated during parse")
        if len(batch["uvs"]) != len(local_positions):
            raise vhcl_format.VHCLFormatError("UV count does not match vertex count in %s" % mesh_name)
        base = len(vertices)
        vertices.extend(local_positions)
        vertex_normals.extend(local_normals)
        vertex_uvs.extend(batch["uvs"])
        material = _create_material(batch, material_cache, opts.import_materials,
                                    texture_resolver if opts.import_textures else None)
        if material.name not in material_indices:
            material_indices[material.name] = len(materials_for_object)
            materials_for_object.append(material)
        mat_index = material_indices[material.name]
        kept = 0
        for a, b, c in batch["triangles"]:
            if a == b or b == c or a == c:
                degenerate_total += 1
                continue
            if min(a, b, c) < 0 or max(a, b, c) >= len(local_positions):
                raise vhcl_format.VHCLFormatError("Triangle index outside batch vertices in %s" % mesh_name)
            faces.append((base + a, base + b, base + c))
            face_material_indices.append(mat_index)
            kept += 1
        batch_manifest.append({"batch_index": int(batch["batch_index"]), "offset": int(batch["offset"]),
            "vertices": len(local_positions), "triangles": len(batch["triangles"]),
            "faces_imported": kept, "material": material.name, "shader_id": int(batch.get("shader_id", 0))})
    if not vertices or not faces:
        return None, 0, 0, degenerate_total
    mesh_name_safe = mesh_name[:60]
    mesh_data = bpy.data.meshes.new("WF_{}{}_{}_Mesh".format(prefix, model["name"][:32], mesh_name_safe))
    mesh_data.from_pydata(vertices, [], faces)
    mesh_data.update(calc_edges=True)
    for material in materials_for_object: mesh_data.materials.append(material)
    if len(mesh_data.polygons) == len(face_material_indices):
        mesh_data.polygons.foreach_set("material_index", face_material_indices)
    else:
        for polygon, material_index in zip(mesh_data.polygons, face_material_indices): polygon.material_index = material_index
    uv_flat = array('f')
    for face in faces:
        for vertex_index in face: uv_flat.extend(vertex_uvs[vertex_index])
    uv_layer = mesh_data.uv_layers.new(name="UVMap")
    uv_layer.data.foreach_set("uv", uv_flat)
    if opts.import_normals and vertex_normals: _apply_normals(mesh_data, vertex_normals, opts)
    obj = bpy.data.objects.new("WF_{}{}_{}".format(prefix, model["name"][:36], mesh_name_safe), mesh_data)
    _link_object(collection, obj)
    if component_obj is not None: _parent_keep_local(obj, component_obj)
    obj["vhcl_model_index"] = int(model["index"])
    obj["vhcl_model_name"] = model["name"]
    obj["vhcl_mesh_name"] = mesh_name
    obj["vhcl_lod"] = _lod_number(mesh_name)
    obj["vhcl_batch_count"] = len(batches)
    obj["vhcl_batches"] = json.dumps(batch_manifest, ensure_ascii=False)
    obj["vhcl_degenerate_triangles_skipped"] = degenerate_total
    obj["vhcl_geometry_space"] = "component_local" if component_obj is not None else "vehicle_space_baked"
    return obj, len(vertices), len(faces), degenerate_total


def _create_component(model, component_collection, root_obj, prefix=""):
    obj = _new_empty(component_collection, "WF_{}Component_{:02d}_{}".format(prefix, model["index"], model["name"]), 'PLAIN_AXES', 0.14)
    _parent_keep_local(obj, root_obj)
    obj.matrix_basis = _matrix_from_vhcl(model["matrix_blender"])
    obj["vhcl_model_index"] = int(model["index"])
    obj["vhcl_model_name"] = model["name"]
    obj["vhcl_dynamic_type"] = model.get("dynamic", "")
    obj["vhcl_external_reference"] = model.get("external", "")
    obj["vhcl_aabb_center"] = list(_source_vector_to_blender(model["aabb"][:3]))
    obj["vhcl_aabb_extents"] = list(_source_vector_to_blender(model["aabb"][3:6]))
    obj["vhcl_shape_count"] = len(model.get("shape_records", []))
    return obj


def _create_dummies(parsed, root_obj, component_objects, collection, prefix=""):
    created = 0
    for index, dummy in enumerate(parsed.get("global_dummies", [])):
        obj = _new_empty(collection, "WF_{}Dummy_{:03d}_{}".format(prefix, index, dummy["name"]), 'ARROWS', 0.08)
        _parent_keep_local(obj, root_obj)
        obj.matrix_basis = _matrix_from_vhcl(vhcl_format.blender_matrix(dummy["matrix"]))
        obj["vhcl_dummy_name"] = dummy["name"]; obj["vhcl_dummy_scope"] = "global"
        created += 1
    for model in parsed["models"]:
        parent = component_objects.get(model["index"], root_obj)
        for index, dummy in enumerate(model.get("dummies", [])):
            obj = _new_empty(collection, "WF_{}Dummy_{}_{}_{}".format(prefix, model["index"], index, dummy["name"]), 'ARROWS', 0.07)
            _parent_keep_local(obj, parent)
            obj.matrix_basis = _matrix_from_vhcl(vhcl_format.blender_matrix(dummy["matrix"]))
            obj["vhcl_dummy_name"] = dummy["name"]; obj["vhcl_dummy_scope"] = "component"
            obj["vhcl_component"] = model["name"]
            created += 1
    return created


def _make_box_mesh(name, bmin, bmax):
    x0,y0,z0 = bmin; x1,y1,z1 = bmax
    verts = [(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0),
             (x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1)]
    faces = [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
    data = bpy.data.meshes.new(name); data.from_pydata(verts, [], faces); data.update()
    return data


def _make_wire_sphere_mesh(name, segments=12, rings=8):
    import math
    verts, faces = [], []
    for ring in range(rings + 1):
        phi = math.pi * ring / rings; z, radius = math.cos(phi), math.sin(phi)
        for seg in range(segments):
            theta = 2.0 * math.pi * seg / segments
            verts.append((radius * math.cos(theta), radius * math.sin(theta), z))
    for ring in range(rings):
        for seg in range(segments):
            a = ring*segments+seg; b = ring*segments+(seg+1)%segments
            c = (ring+1)*segments+(seg+1)%segments; d = (ring+1)*segments+seg
            faces.append((a,b,c,d))
    data = bpy.data.meshes.new(name); data.from_pydata(verts, [], faces); data.update()
    return data


def _box_corners(box, box_mode):
    if box_mode == 'CENTER_EXTENTS':
        c = _source_vector_to_blender(box["center"]); h = _source_vector_to_blender(box["half_extents"])
        return (c[0]-h[0],c[1]-h[1],c[2]-h[2]), (c[0]+h[0],c[1]+h[1],c[2]+h[2])
    lo = _source_vector_to_blender(box["min"]); hi = _source_vector_to_blender(box["max"])
    return tuple(min(a,b) for a,b in zip(lo,hi)), tuple(max(a,b) for a,b in zip(lo,hi))


def _create_collision(parsed, root_obj, collection, box_mode, extra_boxes=(), prefix=""):
    count, sphere_mesh = 0, None
    for index, sphere in enumerate(parsed.get("spheres", [])):
        if sphere_mesh is None: sphere_mesh = _make_wire_sphere_mesh("WF_{}CollisionSphere_Display".format(prefix))
        obj = bpy.data.objects.new("WF_{}CollisionSphere_{:03d}_{}".format(prefix,index,sphere["name"]), sphere_mesh)
        _link_object(collection, obj); _parent_keep_local(obj, root_obj)
        obj.location = _source_vector_to_blender(sphere["center"])
        radius = max(0.0001, float(sphere["radius"])); obj.scale = (radius,radius,radius)
        obj.display_type = 'WIRE'; obj.hide_render = True
        obj["vhcl_collision_type"] = "sphere"; obj["vhcl_source_name"] = sphere["name"]; obj["vhcl_radius"] = radius
        count += 1
    boxes = [(b,box_mode,"vhcl") for b in parsed.get("boxes",[])] + [(b,'MINMAX',"vhcm") for b in extra_boxes]
    for index, (box, mode, origin) in enumerate(boxes):
        bmin,bmax = _box_corners(box,mode)
        data = _make_box_mesh("WF_{}CollisionBox_{:03d}_Mesh".format(prefix,index),bmin,bmax)
        obj = bpy.data.objects.new("WF_{}CollisionBox_{:03d}_{}".format(prefix,index,box["name"]),data)
        _link_object(collection,obj); _parent_keep_local(obj,root_obj)
        obj.display_type='WIRE'; obj.hide_render=True
        obj["vhcl_collision_type"]="box"; obj["vhcl_source_name"]=box["name"]
        obj["vhcl_source_file_type"]=origin; obj["vhcl_box_min"]=list(bmin); obj["vhcl_box_max"]=list(bmax)
        count += 1
    return count


def _cleanup_collection(collection):
    def walk(col):
        for child in list(col.children): walk(child)
        for obj in list(col.objects): bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.collections.remove(col)
    walk(collection)


def _new_vehicle_root(collection, name, source_file, parsed=None):
    root_obj = _new_empty(collection, "WF_Vehicle_{}".format(name), 'CUBE', 0.30)
    root_obj["vhcl_source_file"] = source_file
    if parsed is not None:
        comp = parsed["compression"]
        root_obj["vhcl_wrapper_version"] = int(comp["wrapper_version"])
        root_obj["vhcl_wrapper_verified"] = bool(comp.get("verified", False))
        root_obj["vhcl_crc_present"] = bool(comp.get("crc_present", False))
        root_obj["vhcl_crc_ok"] = bool(comp.get("crc_ok", True))
        root_obj["vhcl_payload_version"] = int(comp["payload_version"])
        root_obj["vhcl_model_count"] = int(parsed["model_count"])
        root_obj["vhcl_payload_bytes"] = int(parsed["payload_bytes"])
        root_obj["vhcl_global_dummy_count"] = len(parsed.get("global_dummies", []))
    return root_obj


def build_vhcl_scene(parsed, opts, parent_collection, root_obj, prefix="",
                     with_dummies=True, with_collision=True, extra_boxes=(),
                     texture_resolver=None, material_cache=None, rig_context=None):
    if rig_context is None:
        rig_context = rig.body_context(parsed, vhcl_format.blender_matrix)
    if opts.create_components and opts.hinge_pivots:
        rig.apply_pivots(parsed, rig_context)
    stats = {"meshes":0,"vertices":0,"triangles":0,"degenerate":0,"components":0,"dummies":0,"collision":0}
    components_collection = _make_collection(parent_collection, "{}Components".format(prefix))
    dummies_collection = _make_collection(parent_collection, "{}Dummies".format(prefix)) if (opts.import_dummies and with_dummies) else None
    collision_collection = _make_collection(parent_collection, "{}Collision".format(prefix)) if (opts.import_collision and with_collision) else None
    component_objects = {}
    if opts.create_components:
        for model in parsed["models"]:
            component_objects[model["index"]] = _create_component(model, components_collection, root_obj, prefix)
            stats["components"] += 1
    groups = defaultdict(list)
    for model in parsed["models"]:
        for batch in model["render_batches"]:
            # "#aofield" é o cubo auxiliar de oclusão de ambiente do pneu, não é geometria visível
            if str(batch.get("material","")).casefold().endswith("#aofield"): continue
            groups[(model["index"],batch["mesh_name"])].append(batch)
    selected_groups = _select_lod_groups(groups, opts.lod)
    geometry_collections, material_cache = {}, material_cache if material_cache is not None else {}
    for (model_index, mesh_name), batches in selected_groups:
        model = parsed["models"][model_index]
        lod = _lod_number(mesh_name)
        destination = geometry_collections.get(lod)
        if destination is None:
            destination = _make_collection(parent_collection,"{}Geometry_LOD{}".format(prefix,lod))
            geometry_collections[lod] = destination
        obj,n_verts,n_tris,n_degenerate = _create_group_mesh(
            model,mesh_name,batches,destination,component_objects.get(model_index),material_cache,opts,
            texture_resolver=texture_resolver,prefix=prefix)
        stats["degenerate"] += n_degenerate
        if obj is not None and opts.skinning:
            world = _matrix_from_vhcl(model["matrix_blender"]) if component_objects else Matrix.Identity(4)
            rig.skin_mesh(obj,model["name"],batches,world,rig_context,root_obj,components_collection)
        if obj is not None:
            stats["meshes"] += 1; stats["vertices"] += n_verts; stats["triangles"] += n_tris
    if dummies_collection is not None:
        stats["dummies"] = _create_dummies(parsed,root_obj,component_objects,dummies_collection,prefix)
    if collision_collection is not None:
        stats["collision"] = _create_collision(parsed,root_obj,collision_collection,opts.box_mode,extra_boxes,prefix)
    return stats


def _load_tires(folder,opts,collection,root_obj,resolver):
    """Ao importar body.vhcl, traz os tire_??_N.vhcl da mesma pasta (menor N)."""
    names=os.listdir(folder)
    for corner in ("fl","fr","rl","rr"):
        pattern=re.compile(r"^tire_%s(?:_(\d+))?\.vhcl$" % corner,re.IGNORECASE)
        found=sorted((int(m.group(1) or 0),n) for n in names for m in [pattern.match(n)] if m)
        if not found: continue
        name=found[0][1]
        try:
            parsed=vhcl_format.parse_vhcl(_read_file(os.path.join(folder,name)),bake_vehicle_space=not opts.create_components)
            build_vhcl_scene(parsed,opts,_make_collection(collection,os.path.splitext(name)[0]),root_obj,
                prefix=os.path.splitext(name)[0]+"__",with_dummies=False,with_collision=False,texture_resolver=resolver)
        except Exception:
            print("{} {}:\n{}".format(_LOG,name,traceback.format_exc()))


def _read_file(path):
    with open(path,'rb') as handle: return handle.read()


def _friendly_error(exc):
    text = str(exc)
    if "CRC32C" in text or "wrapper" in text.casefold():
        text += " | Consulte o relatório do container; wrapper 7+ possui CRC32C por bloco."
    return text


def _make_texture_resolver(folder, opts):
    if not opts.import_textures:
        return None
    search_roots = bmap_texture.discover_game_asset_roots(folder, opts.texture_search_root)
    resolver = bmap_texture.TextureResolver(
        folder, max_side=opts.texture_max_size, pack=opts.pack_textures,
        search_roots=search_roots,
    )
    print("{} Texture search roots: {}".format(_LOG, " | ".join(resolver.roots)))
    print("{} BMAP decoder backend: {}".format(_LOG, bmap_texture.decoder_backend()))
    return resolver


def _texture_summary(resolver):
    if resolver is None: return "texturas desativadas"
    return "{} textura(s) carregada(s), {} ausente(s), {} erro(s)".format(
        resolver.loaded, len(resolver.missing), len(resolver.errors))


def _enable_material_preview(context, enabled=True):
    """Switch the main Blender 3D view to Material Preview after the file dialog closes."""
    if not enabled:
        return
    screens = []
    wm = getattr(context, "window_manager", None)
    if wm is not None:
        for window in wm.windows:
            screen = getattr(window, "screen", None)
            if screen is not None and screen not in screens:
                screens.append(screen)
    screen = getattr(context, "screen", None)
    if screen is not None and screen not in screens:
        screens.append(screen)
    # A file selector can execute in a temporary screen. Include current workspace
    # screens as a fallback so the user's main 3D view is actually switched.
    if not any(any(area.type == 'VIEW_3D' for area in item.areas) for item in screens):
        for item in bpy.data.screens:
            if any(area.type == 'VIEW_3D' for area in item.areas) and item not in screens:
                screens.append(item)
    for item in screens:
        for area in item.areas:
            if area.type == 'VIEW_3D':
                try:
                    shading = area.spaces.active.shading
                    shading.type = 'MATERIAL'
                    if hasattr(shading, "color_type"):
                        shading.color_type = 'MATERIAL'
                except Exception:
                    pass


# -------------------------------------------------------------- operator: single VHCL
class IMPORT_SCENE_OT_wreckfest_vhcl(Operator, ImportHelper):
    """Import one Wreckfest VHCL file."""
    bl_idname = "import_scene.wreckfest_vhcl"
    bl_label = "Import Wreckfest VHCL"
    bl_options = {'UNDO'}
    filename_ext = ".vhcl"
    filter_glob: StringProperty(default="*.vhcl", options={'HIDDEN'})

    lod: EnumProperty(name="LOD", description="Choose detail level; ALL imports all LODs", items=[
        ('LOD0',"LOD 0 (maximum detail)","Meshes without _lodN suffix"),('LOD1',"LOD 1",""),
        ('LOD2',"LOD 2",""),('LOD3',"LOD 3",""),('LOD4',"LOD 4",""),('ALL',"All LODs","")],default='LOD0')
    hinge_pivots: BoolProperty(name="Pivots nas juntas/dobradiças",default=True)
    build_hierarchy: BoolProperty(name="Hierarquia e rodas",default=True)
    skinning: BoolProperty(name="Skinning de deformação (armature)",default=True,
        description="Um osso por nó de deformação. Desative para animar portas/capô em GLB")
    import_dummies: BoolProperty(name="Import dummies",default=True)
    import_collision: BoolProperty(name="Import collision proxies",default=False)
    create_components: BoolProperty(name="Preserve components and transforms",default=True)
    import_materials: BoolProperty(name="Create materials",default=True)
    import_textures: BoolProperty(name="Load BMAP textures",default=True,description="Find and decode .bmap files in this folder and subfolders")
    texture_max_size: IntProperty(name="Max texture size",default=512,min=0,max=16384,description="512 = faster import; 1024/2048 = more detail; 0 = full resolution")
    pack_textures: BoolProperty(name="Pack textures into .blend",default=True)
    show_material_preview: BoolProperty(name="Show textures in viewport", default=True,
        description="Switch 3D Viewport to Material Preview after import")
    texture_search_root: StringProperty(
        name="Game asset root", subtype='DIR_PATH', default="",
        description="Optional game folder containing data/. It is auto-detected from the selected vehicle path when possible",
    )
    import_normals: BoolProperty(name="Import source normals",default=True)
    experimental_normals: BoolProperty(name="Split normals on Blender 5.1+ (experimental)",default=False,
        description="Calls Blender's native custom split-normal API. This previously crashed Blender 5.1.1; save first.")
    box_mode: EnumProperty(name="Collision boxes",default='MINMAX',items=[
        ('MINMAX',"Min / Max (AABB)","Six values are minimum corner + maximum corner"),
        ('CENTER_EXTENTS',"Center / half-extents","Legacy interpretation")])

    def draw(self, context):
        layout=self.layout
        for name in ("lod","hinge_pivots","build_hierarchy","skinning","import_dummies","import_collision","create_components","import_materials","import_textures","texture_max_size","pack_textures","show_material_preview","texture_search_root","import_normals","experimental_normals","box_mode"):
            layout.prop(self,name)

    def execute(self, context):
        filepath=bpy.path.abspath(self.filepath)
        if not os.path.isfile(filepath):
            self.report({'ERROR'},"File not found: "+filepath); return {'CANCELLED'}
        opts=_Options(self)
        try: parsed=vhcl_format.parse_vhcl(_read_file(filepath),bake_vehicle_space=not opts.create_components)
        except Exception as exc:
            self.report({'ERROR'},"VHCL read failed: {}".format(_friendly_error(exc)))
            print("{} Parse error:\n{}".format(_LOG,traceback.format_exc())); return {'CANCELLED'}
        source_name=os.path.splitext(os.path.basename(filepath))[0]
        root_collection=bpy.data.collections.new("Wreckfest_{}".format(source_name)); context.scene.collection.children.link(root_collection)
        resolver=_make_texture_resolver(os.path.dirname(filepath),opts)
        try:
            root_obj=_new_vehicle_root(root_collection,source_name,os.path.basename(filepath),parsed)
            stats=build_vhcl_scene(parsed,opts,root_collection,root_obj,texture_resolver=resolver)
            if source_name.casefold()=="body":
                _load_tires(os.path.dirname(filepath),opts,root_collection,root_obj,resolver)
            if opts.create_components and opts.build_hierarchy:
                rig.build_hierarchy(root_obj,root_collection)
            for obj in context.selected_objects: obj.select_set(False)
            root_obj.select_set(True); context.view_layer.objects.active=root_obj
            _enable_material_preview(context, opts.show_material_preview)
        except Exception as exc:
            _cleanup_collection(root_collection)
            self.report({'ERROR'},"Object creation failed: {}".format(exc))
            print("{} Import error:\n{}".format(_LOG,traceback.format_exc())); return {'CANCELLED'}
        if not parsed["compression"].get("crc_ok",True):
            self.report({'WARNING'},"One or more container CRC32C checks failed; inspect Console")
        elif not parsed["compression"].get("verified",True):
            self.report({'WARNING'},"Container wrapper {} parsed but has no known sample validation".format(parsed["compression"]["wrapper_version"]))
        if resolver:
            print("{} Texture cache: {} loaded, {} memory hits, {} disk PNG cache hits; {} BMAP indexed".format(
                _LOG, resolver.loaded, resolver.cache_hits, resolver.disk_cache_hits, resolver.indexed_files))
            for item in resolver.loaded_paths:
                print("{} Texture linked: {} [{}] -> {}".format(_LOG, item["source"], item["role"], item["image"]))
        if resolver and (resolver.missing or resolver.errors):
            for missing_path in resolver.missing:
                print("{} Missing BMAP: {}".format(_LOG, missing_path))
            for error in resolver.errors:
                print("{} Texture error: {}".format(_LOG, error))
        self.report({'INFO'},"VHCL: {meshes} meshes, {vertices} vertices, {triangles} faces; {}".format(_texture_summary(resolver),**stats))
        return {'FINISHED'}


# -------------------------------------------------------------- folder scanner / variants
_SCAN_CACHE={}


def _folder_signature(folder):
    try:
        entries=[]
        for name in sorted(os.listdir(folder),key=str.casefold):
            path=os.path.join(folder,name)
            ext=os.path.splitext(name)[1].casefold()
            if ext not in (".vhcl",".vhcm",".vvpm"): continue
            try:
                st=os.stat(path); entries.append((name.casefold(),st.st_size,st.st_mtime_ns))
            except OSError: entries.append((name.casefold(),-1,-1))
        return (os.path.abspath(folder),tuple(entries))
    except OSError:
        return None


def scan_vehicle_folder(folder):
    signature=_folder_signature(folder)
    if signature is None: return None
    cached=_SCAN_CACHE.get(signature)
    if cached is not None: return cached
    try: names=os.listdir(folder)
    except OSError: return None
    files={}
    for name in names:
        stem,ext=os.path.splitext(name)
        if ext.casefold()==".vhcl": files[stem.casefold()]=os.path.join(folder,name)
    slots,variants,boxes,errors,meta_files=[],[],[],[],[]
    track_front=track_rear=None
    for name in sorted(names,key=str.casefold):
        ext=os.path.splitext(name)[1].casefold()
        if ext not in (".vhcm",".vvpm"): continue
        try:
            blob=_read_file(os.path.join(folder,name))
            meta=meta_format.parse_vhcm(blob) if ext==".vhcm" else meta_format.parse_vvpm(blob)
        except Exception as exc:
            errors.append("{}: {}".format(name,exc)); continue
        meta_files.append(name)
        compression = meta.get("compression", {})
        if not compression.get("crc_ok", True):
            errors.append("{}: CRC32C mismatch in {} block(s)".format(name, len(compression.get("crc_failures", []))))
        elif not compression.get("verified", True):
            errors.append("{}: wrapper {} was parsed but has no known sample validation".format(
                name, compression.get("wrapper_version", "?")))
        for slot in meta.get("slots",[]):
            if slot not in slots: slots.append(slot)
        variants.extend(meta.get("variants",[])); boxes.extend(meta.get("collision_boxes",[]))
        if meta.get("track_width_front") is not None: track_front=meta["track_width_front"]
        if meta.get("track_width_rear") is not None: track_rear=meta["track_width_rear"]
    groups,orphans=meta_format.group_variants(slots,variants)
    result={"folder":folder,"files":files,"groups":groups,"orphans":orphans,"boxes":boxes,
            "errors":errors,"meta_files":meta_files,"track_width_front":track_front,"track_width_rear":track_rear,
            "signature":signature}
    _SCAN_CACHE.clear(); _SCAN_CACHE[signature]=result
    return result


class IMPORT_SCENE_OT_wreckfest_vehicle_folder(Operator,ImportHelper):
    """Import body and selected visual-part variants from a Wreckfest vehicle folder."""
    bl_idname="import_scene.wreckfest_vehicle_folder"
    bl_label="Import Wreckfest Vehicle Folder"
    bl_options={'UNDO'}
    filename_ext=".vhcl"
    filter_glob:StringProperty(default="*.vhcl;*.vhcm;*.vvpm",options={'HIDDEN'})
    preset:EnumProperty(name="Parts",default='DEFAULT',items=[
        ('DEFAULT',"Default (lowest index)","One available variant per slot; DLC excluded unless enabled"),
        ('BODY',"Body only","Import body.vhcl only"),
        ('ALL',"All variants","Imports all available variants; many objects may overlap")])
    overrides:StringProperty(name="Variants",default="",description="Per-slot choices, e.g. hood=2 tire_fl=3 bumper_front=1")
    skip_slots:StringProperty(name="Skip slots",default="",description="Slots to skip, e.g. prop mask window_bar")
    include_dlc:BoolProperty(name="Include DLC parts",default=False)
    lod:EnumProperty(name="LOD",default='LOD0',items=[('LOD0',"LOD 0",""),('LOD1',"LOD 1",""),('LOD2',"LOD 2",""),('LOD3',"LOD 3",""),('LOD4',"LOD 4",""),('ALL',"All LODs","")])
    hinge_pivots: BoolProperty(name="Pivots nas juntas/dobradiças",default=True)
    build_hierarchy: BoolProperty(name="Hierarquia e rodas",default=True)
    skinning: BoolProperty(name="Skinning de deformação (armature)",default=True,
        description="Um osso por nó de deformação. Desative para animar portas/capô em GLB")
    import_dummies:BoolProperty(name="Import dummies (body)",default=True)
    import_collision:BoolProperty(name="Import collision (body + VHCM)",default=False)
    create_components:BoolProperty(name="Preserve components and transforms",default=True)
    import_materials:BoolProperty(name="Create materials",default=True)
    import_textures:BoolProperty(name="Load BMAP textures",default=True)
    texture_max_size:IntProperty(name="Max texture size",default=512,min=0,max=16384,description="512 = faster import; 1024/2048 = more detail; 0 = full resolution")
    pack_textures:BoolProperty(name="Pack textures into .blend",default=True)
    show_material_preview:BoolProperty(name="Show textures in viewport",default=True)
    texture_search_root:StringProperty(name="Game asset root",subtype='DIR_PATH',default="",
        description="Optional game folder containing data/. Auto-detected from the vehicle path when possible")
    import_normals:BoolProperty(name="Import source normals",default=True)
    experimental_normals:BoolProperty(name="Split normals on Blender 5.1+ (experimental)",default=False)
    box_mode:EnumProperty(name="Collision boxes",default='MINMAX',items=[('MINMAX',"Min / Max (AABB)",""),('CENTER_EXTENTS',"Center / half-extents","")])

    def draw(self,context):
        layout=self.layout
        layout.prop(self,"preset"); layout.prop(self,"overrides"); layout.prop(self,"skip_slots")
        layout.prop(self,"include_dlc"); layout.prop(self,"lod")
        col=layout.column(align=True)
        for name in ("hinge_pivots","build_hierarchy","skinning","import_dummies","import_collision","create_components","import_materials","import_textures","texture_max_size","pack_textures","show_material_preview","texture_search_root","import_normals","experimental_normals","box_mode"):
            col.prop(self,name)
        try:
            folder=os.path.dirname(bpy.path.abspath(self.filepath)); info=scan_vehicle_folder(folder) if os.path.isdir(folder) else None
        except Exception: info=None
        if info:
            box=layout.box(); count=sum(len(v) for v in info["groups"].values())
            box.label(text="{} VHCL files | {} slots | {} variants".format(len(info["files"]),len(info["groups"]),count))
            if info.get("track_width_front") is not None:
                box.label(text="Track width F/R: {:.3f} / {:.3f}".format(info["track_width_front"],info["track_width_rear"]))
            shown=0
            for slot,items in info["groups"].items():
                if len(items)>1 and shown<24:
                    box.label(text="{}: {}".format(slot," ".join(str(i) for i,_ in items))); shown+=1
            for err in info["errors"][:3]: box.label(text=err[:80],icon='ERROR')

    def execute(self,context):
        folder=os.path.dirname(bpy.path.abspath(self.filepath))
        if not os.path.isdir(folder): self.report({'ERROR'},"Folder not found: "+folder); return {'CANCELLED'}
        try: overrides=meta_format.parse_overrides(self.overrides)
        except ValueError as exc: self.report({'ERROR'},str(exc)); return {'CANCELLED'}
        info=scan_vehicle_folder(folder)
        if info is None: self.report({'ERROR'},"Could not scan folder: "+folder); return {'CANCELLED'}
        selected_stem=os.path.splitext(os.path.basename(self.filepath))[0].casefold()
        files=info["files"]
        body_path=files.get("body") or (files.get(selected_stem) if selected_stem in files else None)
        if body_path is None: self.report({'ERROR'},"body.vhcl not found in "+folder); return {'CANCELLED'}
        chosen,missing,warnings=meta_format.select_variants(info["groups"],set(files),self.preset,self.include_dlc,
            overrides,re.split(r"[,;\s]+",self.skip_slots))
        if not info["meta_files"]: warnings.append("No readable VHCM/VVPM metadata found; importing body only")
        warnings.extend(info["errors"])
        opts=_Options(self); wm=context.window_manager
        folder_name=os.path.basename(folder.rstrip("\\/")) or "vehicle"
        top=bpy.data.collections.new("Wreckfest_{}".format(folder_name)); context.scene.collection.children.link(top)
        parts=[("body",body_path,True)]+[(name,files[name.casefold()],False) for name in chosen if name.casefold()!="body"]
        wm.progress_begin(0,len(parts)); installed,failures=[],[]; totals=defaultdict(int)
        resolver=_make_texture_resolver(folder,opts); material_cache={}
        rig_context=None
        try:
            root_obj=_new_empty(top,"WF_Vehicle_{}".format(folder_name),'CUBE',0.30)
            root_obj["vhcl_source_folder"]=folder
            root_obj["vhcl_metadata_files"]=json.dumps(info["meta_files"])
            if info.get("track_width_front") is not None: root_obj["vhcl_track_width_front"]=float(info["track_width_front"])
            if info.get("track_width_rear") is not None: root_obj["vhcl_track_width_rear"]=float(info["track_width_rear"])
            for step,(label,path,is_body) in enumerate(parts):
                wm.progress_update(step)
                try: parsed=vhcl_format.parse_vhcl(_read_file(path),bake_vehicle_space=not opts.create_components)
                except Exception as exc:
                    failures.append("{}: {}".format(label,_friendly_error(exc)))
                    print("{} {}:\n{}".format(_LOG,label,traceback.format_exc()))
                    if is_body: raise
                    continue
                comp=parsed["compression"]
                if not comp.get("crc_ok", True):
                    warnings.append("{}: CRC32C mismatch in {} block(s)".format(label, len(comp.get("crc_failures", []))))
                elif not comp.get("verified", True):
                    warnings.append("{}: wrapper {} parsed without known sample validation".format(label, comp.get("wrapper_version", "?")))
                if is_body:
                    root_obj["vhcl_wrapper_version"]=int(comp["wrapper_version"])
                    root_obj["vhcl_payload_version"]=int(comp["payload_version"])
                    root_obj["vhcl_wrapper_verified"]=bool(comp.get("verified", False))
                    root_obj["vhcl_crc_present"]=bool(comp.get("crc_present", False))
                    root_obj["vhcl_crc_ok"]=bool(comp.get("crc_ok",True))
                part_collection=_make_collection(top,label)
                if is_body:
                    rig_context=rig.body_context(parsed,vhcl_format.blender_matrix)
                stats=build_vhcl_scene(parsed,opts,part_collection,root_obj,
                    prefix="" if is_body else label+"__",with_dummies=is_body,with_collision=is_body,
                    extra_boxes=info["boxes"] if is_body else (),texture_resolver=resolver,material_cache=material_cache,rig_context=rig_context)
                installed.append(label)
                for key,value in stats.items(): totals[key]+=value
            if opts.create_components and opts.build_hierarchy:
                rig.build_hierarchy(root_obj,top,info.get("track_width_front"),info.get("track_width_rear"))
            root_obj["vhcl_installed_parts"]=json.dumps(installed)
            root_obj["vhcl_missing_files"]=json.dumps(missing)
            root_obj["vhcl_slots"]=json.dumps({s:[n for _,n in v] for s,v in info["groups"].items()})
            for obj in context.selected_objects: obj.select_set(False)
            root_obj.select_set(True); context.view_layer.objects.active=root_obj
            _enable_material_preview(context, opts.show_material_preview)
        except Exception as exc:
            wm.progress_end(); _cleanup_collection(top)
            self.report({'ERROR'},"Failed to import body: {}".format(exc))
            print("{} Folder import error:\n{}".format(_LOG,traceback.format_exc())); return {'CANCELLED'}
        wm.progress_end()
        for text in warnings+failures: print("{} WARNING: {}".format(_LOG,text))
        if missing: print("{} {} metadata variant(s) have no matching VHCL: {}{}".format(_LOG,len(missing),", ".join(missing[:20])," ..." if len(missing)>20 else ""))
        if resolver:
            print("{} Texture cache: {} loaded, {} memory hits, {} disk PNG cache hits; {} BMAP indexed".format(
                _LOG, resolver.loaded, resolver.cache_hits, resolver.disk_cache_hits, resolver.indexed_files))
            for item in resolver.loaded_paths:
                print("{} Texture linked: {} [{}] -> {}".format(_LOG,item["source"],item["role"],item["image"]))
            for missing_path in resolver.missing: print("{} Missing BMAP: {}".format(_LOG,missing_path))
            for error in resolver.errors: print("{} Texture decode error: {}".format(_LOG,error))
        warning_count=len(warnings)+len(failures)+(len(resolver.errors)+len(resolver.missing) if resolver else 0)
        level={'WARNING'} if warning_count else {'INFO'}
        self.report(level,"Imported {} parts ({} meshes, {} vertices, {} faces); {}. {} warning(s)/failure(s) — see Console.".format(
            len(installed),totals['meshes'],totals['vertices'],totals['triangles'],_texture_summary(resolver),warning_count))
        return {'FINISHED'}


# ------------------------------------------------------------------- registration
def menu_func_import(self,context):
    self.layout.operator(IMPORT_SCENE_OT_wreckfest_vhcl.bl_idname,text="Wreckfest Vehicle (.vhcl)")
    self.layout.operator(IMPORT_SCENE_OT_wreckfest_vehicle_folder.bl_idname,text="Wreckfest Vehicle Folder (.vhcl + metadata)")

_classes=(IMPORT_SCENE_OT_wreckfest_vhcl,IMPORT_SCENE_OT_wreckfest_vehicle_folder)


def _import_menu():
    return getattr(bpy.types,"TOPBAR_MT_file_import",None) or getattr(bpy.types,"INFO_MT_file_import",None)


# Store registrations outside the module so they survive a Python module reload.
_REGISTRY_KEY = "_WRECKFEST_VHCL_ADDON_REGISTRY_V122"


def _remove_old_menu_callbacks(menu):
    """Remove stale callbacks left by re-running/reloading this add-on."""
    # First remove the callback from a previous registration tracked in driver_namespace.
    registry = bpy.app.driver_namespace.pop(_REGISTRY_KEY, None)
    if registry:
        old_menu, old_callback, old_classes = registry
        try:
            if old_menu is not None and old_callback is not None:
                old_menu.remove(old_callback)
        except Exception:
            pass
        for old_cls in reversed(old_classes or ()):
            try:
                bpy.utils.unregister_class(old_cls)
            except Exception:
                pass
    # Handle installations upgraded from versions that did not keep a registry.
    # Blender exposes already registered RNA classes through bpy.types.
    for cls in reversed(_classes):
        registered = getattr(bpy.types, cls.__name__, None)
        if registered is not None:
            try:
                bpy.utils.unregister_class(registered)
            except Exception:
                pass
    # Menu callbacks from an older module object are not equal to this module's
    # function object. Remove same-named callbacks where Blender exposes the list.
    if menu is not None:
        try:
            draw_functions = list(getattr(menu.draw, "_draw_funcs", ()))
            for callback in draw_functions:
                if (getattr(callback, "__name__", "") == "menu_func_import" and
                        "wreckfest_vhcl" in getattr(callback, "__module__", "").casefold()):
                    try:
                        menu.remove(callback)
                    except Exception:
                        pass
        except Exception:
            pass


def register():
    menu = _import_menu()
    _remove_old_menu_callbacks(menu)
    registered = []
    try:
        for cls in _classes:
            bpy.utils.register_class(cls)
            registered.append(cls)
        if menu is not None:
            menu.append(menu_func_import)
        bpy.app.driver_namespace[_REGISTRY_KEY] = (menu, menu_func_import, tuple(registered))
    except Exception:
        if menu is not None:
            try:
                menu.remove(menu_func_import)
            except Exception:
                pass
        for cls in reversed(registered):
            try:
                bpy.utils.unregister_class(cls)
            except Exception:
                pass
        raise


def unregister():
    registry = bpy.app.driver_namespace.pop(_REGISTRY_KEY, None)
    menu = registry[0] if registry else _import_menu()
    callback = registry[1] if registry else menu_func_import
    classes = registry[2] if registry else _classes
    if menu is not None and callback is not None:
        try:
            menu.remove(callback)
        except Exception:
            pass
    for cls in reversed(classes):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass

if __name__=="__main__": register()
