"""Load in Blender with runpy.run_path('/path/scene_blender.py').

Creates a fresh scene. Keep the companion blender_data folder and textures.
"""

import json
from pathlib import Path
import sys

import bpy
from mathutils import Matrix
import numpy as np

# DCC world Y up -> Blender world Z up. Camera-local optical axis stays -Z.
_UP = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))


def _coordinates(vertices):
    return np.ascontiguousarray(vertices[:, [0, 2, 1]] * [1, -1, 1], dtype=np.float32)


def _camera(scene, c):
    width, height = c["width"], c["height"]
    r = scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = width, height, 100
    r.fps = max(1, round(c["fps"]))
    r.fps_base = r.fps / c["fps"]
    aspect = c["pixel_aspect"]
    r.pixel_aspect_x, r.pixel_aspect_y = max(aspect, 1), max(1 / aspect, 1)
    if (r.resolution_x, r.resolution_y) != (width, height) or abs(
        r.pixel_aspect_x / r.pixel_aspect_y - aspect
    ) > 1e-5:
        raise ValueError("Blender cannot represent the requested resolution or pixel aspect")
    data = bpy.data.cameras.new("MatchmoveCamera")
    data.sensor_fit = "HORIZONTAL"
    aperture = c["aperture_mm"][0]
    data.sensor_width = aperture
    data.sensor_height = c["aperture_mm"][1]
    data.lens = c["focal_mm"]
    # Blender normalizes BOTH film offsets to sensor width in horizontal fit.
    data.shift_x = c["offset_mm"][0] / aperture
    data.shift_y = c["offset_mm"][1] / aperture
    data.clip_start, data.clip_end = c["near"], c["far"]
    if abs(data.lens - c["focal_mm"]) > 1e-4 or abs(data.sensor_width - aperture) > 1e-4:
        raise ValueError("Requested lens or aperture exceeds Blender camera limits")
    obj = bpy.data.objects.new("MatchmoveCamera", data)
    scene.collection.objects.link(obj)
    scene.camera = obj
    obj.rotation_mode = "QUATERNION"
    previous = None
    for t, matrix in enumerate(c["world_from_camera"], c["first"]):
        transform = _UP @ Matrix(matrix)
        q = transform.to_quaternion()
        if previous is not None and q.dot(previous) < 0:
            q.negate()
        previous = q.copy()
        obj.location = transform.translation
        obj.rotation_quaternion = q
        obj.keyframe_insert(data_path="location", frame=t)
        obj.keyframe_insert(data_path="rotation_quaternion", frame=t)


def _material(obj, path):
    image = bpy.data.images.load(str(path), check_existing=False)
    image.pack()
    material = bpy.data.materials.new(obj.name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    link = material.node_tree.links.new
    nodes.clear()
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = image
    tex.location.x = -550
    emission = nodes.new("ShaderNodeEmission")
    transparent = nodes.new("ShaderNodeBsdfTransparent")
    emission.location = (-250, -90)
    transparent.location = (-250, 90)
    mix = nodes.new("ShaderNodeMixShader")
    output = nodes.new("ShaderNodeOutputMaterial")
    output.location.x = 250
    link(tex.outputs["Color"], emission.inputs["Color"])
    link(tex.outputs["Alpha"], mix.inputs[0])
    link(transparent.outputs[0], mix.inputs[1])
    link(emission.outputs[0], mix.inputs[2])
    link(mix.outputs[0], output.inputs["Surface"])
    obj.data.materials.append(material)


def _mesh(scene, root, folder, index, desc, c):
    name = desc["name"]
    data = bpy.data.meshes.new(name)
    with np.load(folder / f"mesh_{index}.npz", allow_pickle=False) as arrays:
        vertices = _coordinates(arrays["vertices"])
        faces = np.ascontiguousarray(arrays["faces"], dtype=np.int32)
        data.vertices.add(len(vertices))
        data.vertices.foreach_set("co", vertices.ravel())
        data.loops.add(faces.size)
        data.loops.foreach_set("vertex_index", faces.ravel())
        data.polygons.add(len(faces))
        data.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
        data.update(calc_edges=True)
        uv = data.uv_layers.new(name="UVMap")
        values = np.ascontiguousarray(arrays["uv"][faces.ravel()], dtype=np.float32)
        uv.data.foreach_set("uv", values.ravel())
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    if desc["texture"]:
        path = (root / desc["texture"]).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("Texture outside the scene folder")
        _material(obj, path)
    if desc["animated"]:
        obj.shape_key_add(name="Basis", from_mix=False)
        for t in range(c["first"], c["last"] + 1):
            values = np.load(folder / f"mesh_{index}_{t-c['first']}.npy", allow_pickle=False)
            key = obj.shape_key_add(name=f"Frame_{t}", from_mix=False)
            key.data.foreach_set("co", _coordinates(values).ravel())
            for frame, value in ((t - 1, 0.0), (t, 1.0), (t + 1, 0.0)):
                key.value = value
                key.keyframe_insert(data_path="value", frame=frame)
    if desc["visible"] is not None:
        for t, visible in enumerate(desc["visible"], c["first"]):
            obj.hide_render = not visible
            obj.keyframe_insert(data_path="hide_render", frame=t)


def load(root, native=()):
    root = Path(root).resolve()
    folder = root / "blender_data"
    exchange = json.loads((folder / "scene.json").read_text(encoding="utf-8"))
    c = exchange["camera"]
    if native:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        scene.name = "Matchmove"
    else:
        scene = bpy.data.scenes.new("Matchmove")
        bpy.context.window.scene = scene
    scene.view_settings.view_transform = "Standard"
    scene.frame_start, scene.frame_end = c["first"], c["last"]
    if (scene.frame_start, scene.frame_end) != (c["first"], c["last"]):
        raise ValueError("Requested frame numbers exceed Blender timeline limits")
    _camera(scene, c)
    for i, desc in enumerate(exchange["meshes"]):
        _mesh(scene, root, folder, i, desc, c)
    scene.frame_set(c["first"])
    if "blend" in native:
        result = bpy.ops.wm.save_as_mainfile(
            filepath=str(root / "scene.blend"), relative_remap=True, check_existing=False
        )
        if "FINISHED" not in result:
            raise RuntimeError("Blender could not save the scene")
    if "abc" in native:
        result = bpy.ops.wm.alembic_export(
            filepath=str(root / "scene.abc"),
            check_existing=False,
            start=c["first"],
            end=c["last"],
            xsamples=1,
            gsamples=1,
            uvs=True,
            normals=True,
            as_background_job=False,
        )
        if "FINISHED" not in result:
            raise RuntimeError("Blender could not write Alembic")
    return scene


if "--rif-build" in sys.argv and bpy.app.background:
    argv = sys.argv[sys.argv.index("--rif-build") + 1 :]
    load(argv[0], argv[1:])
else:
    load(Path(__file__).resolve().parent)
