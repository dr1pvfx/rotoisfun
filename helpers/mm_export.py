"""Portable matchmove scenes. Inputs use OpenCV pixel centers and camera-to-world poses."""

import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np

import mm_materialx

# Right-handed world and camera both change from X right / Y down / Z forward
# to X right / Y up / -Z forward. USD uses row vectors, Blender uses columns.
_CV = np.diag([1.0, -1.0, -1.0, 1.0])
_AXES = np.array([1.0, -1.0, -1.0], dtype=np.float32)


def _camera(poses, K, width, height, first, fps, sensor_width):
    k = np.asarray(K, dtype=np.float64)
    poses = np.asarray(poses, dtype=np.float64)
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or not np.allclose(k[2], [0, 0, 1])
        or k[0, 1]
        or k[1, 0]
        or not all(
            math.isfinite(x) and x > 0 for x in (width, height, k[0, 0], k[1, 1], sensor_width, fps)
        )
    ):
        raise ValueError("Invalid undistorted camera intrinsics")
    if (
        poses.ndim != 3
        or poses.shape[1:] != (4, 4)
        or not len(poses)
        or not np.isfinite(poses).all()
        or not np.allclose(poses[:, 3], [0, 0, 0, 1])
        or not np.allclose(np.linalg.det(poses[:, :3, :3]), 1, atol=1e-4)
        or not np.allclose(poses[:, :3, :3].transpose(0, 2, 1) @ poses[:, :3, :3], np.eye(3), atol=1e-4)
    ):
        raise ValueError("Expected rigid camera-to-world poses")
    fx, fy = k[0, 0], k[1, 1]
    # Film coordinates measure from image edges. K measures from pixel centers.
    dx, dy = width / 2 - (k[0, 2] + 0.5), k[1, 2] + 0.5 - height / 2
    f = fx * sensor_width / width
    return dict(
        width=int(width),
        height=int(height),
        first=int(first),
        fps=float(fps),
        last=int(first) + len(poses) - 1,
        pixel_aspect=float(fy / fx),
        aperture_mm=[float(sensor_width), float(f * height / fy)],
        offset_mm=[float(f * dx / fx), float(f * dy / fy)],
        focal_mm=float(f),
        near=0.001,
        far=1_000_000.0,
        world_from_camera=(_CV @ poses @ _CV).tolist(),
    )


def _checked(root, meshes, count):
    names = set()
    for mesh in meshes:
        name = mesh["name"]
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]{0,95}", name) or name.lower() in names:
            raise ValueError("Use unique ASCII mesh identifiers")
        names.add(name.lower())
        tex = mesh.get("texture")
        if tex is not None:
            if (
                not re.fullmatch(r"[a-zA-Z0-9_./-]+", tex)
                or any(p in ("", ".", "..") for p in tex.split("/"))
                or not (root / tex).resolve(strict=True).is_relative_to(root.resolve())
                or not (root / tex).is_file()
            ):
                raise ValueError("Textures must be generated inside the export")
        v, f, uv = (np.asarray(mesh[k]) for k in ("vertices", "faces", "uv"))
        if (
            v.ndim != 2
            or v.shape[1] != 3
            or not len(v)
            or not np.isfinite(v).all()
            or uv.shape != (len(v), 2)
            or not np.isfinite(uv).all()
            or f.ndim != 2
            or f.shape[1] != 3
            or not len(f)
            or f.dtype.kind not in "ui"
            or f.min() < 0
            or f.max() >= len(v)
        ):
            raise ValueError(f"Invalid textured mesh {name}")
        samples = mesh.get("samples")
        if samples is not None:
            if len(samples) != count:
                raise ValueError(f"Mismatched animation length for {name}")
            for sample in samples:
                if np.shape(sample) != v.shape or not np.isfinite(sample).all():
                    raise ValueError(f"Invalid vertex sample for {name}")
        visible = mesh.get("visible")
        if visible is not None:
            if len(visible) != count:
                raise ValueError(f"Mismatched visibility length for {name}")
            visible = list(map(bool, visible))
        yield dict(name=name, vertices=v, faces=f, uv=uv, texture=tex, samples=samples, visible=visible)


def _vec(v):
    return "(" + ", ".join("%.10g" % n for n in v) + ")"


def _array(stream, array, fmt):
    """Emit bounded chunks so a projected frame never becomes one enormous string."""
    stream.write("[")
    for start in range(0, len(array), 8192):
        if start:
            stream.write(", ")
        stream.write(", ".join(fmt(row) for row in array[start : start + 8192]))
    stream.write("]")


def _material(stream, mesh, materialx=False):
    name = mesh["name"]
    base = f"/Matchmove/Looks/Mat_{name}"
    stream.write(f"""        def Material "Mat_{name}"
        {{
            token outputs:surface.connect = <{base}/Surface.outputs:surface>
""")
    if materialx:
        mm_materialx.write_usd(stream, base, mesh["texture"])
    stream.write(f"""\
            def Shader "Surface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0, 0, 0)
                color3f inputs:emissiveColor.connect = <{base}/Image.outputs:rgb>
                float inputs:opacity.connect = <{base}/Image.outputs:a>
                token outputs:surface
            }}
            def Shader "Image"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @{mesh['texture']}@
                token inputs:sourceColorSpace = "sRGB"
                float2 inputs:st.connect = <{base}/UV.outputs:result>
                float3 outputs:rgb
                float outputs:a
            }}
            def Shader "UV"
            {{
                uniform token info:id = "UsdPrimvarReader_float2"
                string inputs:varname = "st"
                float2 outputs:result
            }}
        }}
""")


def _usd(root, c, meshes, materialx=False):
    with (root / "scene.usda").open("w", encoding="utf-8") as s:
        s.write(f"""#usda 1.0
(
    defaultPrim = "Matchmove"
    upAxis = "Y"
    metersPerUnit = 1
    startTimeCode = {c['first']}
    endTimeCode = {c['last']}
    framesPerSecond = {c['fps']}
    timeCodesPerSecond = {c['fps']}
)
def Xform "Matchmove"
{{
    def Camera "Camera"
    {{
        token projection = "perspective"
        float2 clippingRange = ({c['near']}, {c['far']})
        float focalLength = {c['focal_mm']/100}
        float horizontalAperture = {c['aperture_mm'][0]/100}
        float verticalAperture = {c['aperture_mm'][1]/100}
        float horizontalApertureOffset = {c['offset_mm'][0]/100}
        float verticalApertureOffset = {c['offset_mm'][1]/100}
        matrix4d xformOp:transform.timeSamples = {{
""")
        for frame, world in enumerate(c["world_from_camera"], c["first"]):
            s.write(f"            {frame}: (")
            s.write(", ".join(_vec(v) for v in np.asarray(world).T))
            s.write("),\n")
        s.write("""        }
        uniform token[] xformOpOrder = ["xformOp:transform"]
    }
    def RenderSettings "Render"
    {
        rel camera = </Matchmove/Camera>
""")
        s.write(f"        int2 resolution = ({c['width']}, {c['height']})\n")
        s.write(f"        float pixelAspectRatio = {c['pixel_aspect']}\n")
        s.write('    }\n    def Scope "Looks"\n    {\n')
        for mesh in meshes:
            if mesh["texture"]:
                _material(s, mesh, materialx)
        s.write('    }\n    def Xform "Geometry"\n    {\n')
        for m in meshes:
            name = m["name"]
            s.write(f'        def Mesh "{name}"')
            if m["texture"]:
                s.write(' (prepend apiSchemas = ["MaterialBindingAPI"])')
            s.write("\n        {\n")
            if m["texture"]:
                s.write(f"            rel material:binding = </Matchmove/Looks/Mat_{name}>\n")
            s.write('            uniform token subdivisionScheme = "none"\n')
            s.write("            uniform bool doubleSided = true\n")
            s.write("            int[] faceVertexCounts = ")
            _array(s, m["faces"], lambda _: "3")
            s.write("\n            int[] faceVertexIndices = ")
            _array(s, m["faces"].ravel(), str)
            s.write("\n            texCoord2f[] primvars:st = ")
            _array(s, m["uv"], _vec)
            s.write(' (interpolation = "vertex")\n')
            if m["visible"] is not None:
                s.write("            token visibility.timeSamples = {\n")
                for t, visible in enumerate(m["visible"], c["first"]):
                    visibility = "inherited" if visible else "invisible"
                    s.write(f'                {t}: "{visibility}",\n')
                s.write("            }\n")
            if m["samples"] is None:
                s.write("            point3f[] points = ")
                _array(s, m["vertices"] * _AXES, _vec)
                s.write("\n")
            else:
                s.write("            point3f[] points.timeSamples = {\n")
                for t, sample in enumerate(m["samples"], c["first"]):
                    s.write(f"                {t}: ")
                    _array(s, sample * _AXES, _vec)
                    s.write(",\n")
                s.write("            }\n")
            s.write("        }\n")
        s.write("    }\n}\n")


def _obj(root, meshes):
    with (root / "scene.obj").open("w", encoding="utf-8") as obj, (root / "scene.mtl").open(
        "w", encoding="utf-8"
    ) as mtl:
        obj.write("# rotoisfun, +Y up, -Z camera forward, static reference shapes\nmtllib scene.mtl\n")
        offset = 1
        for mesh in meshes:
            name = mesh["name"]
            obj.write(f"o {name}\n")
            np.savetxt(obj, mesh["vertices"] * _AXES, fmt="v %.9g %.9g %.9g")
            np.savetxt(obj, mesh["uv"], fmt="vt %.9g %.9g")
            obj.write(f"usemtl Mat_{name}\n")
            for a, b, d in mesh["faces"].astype(np.int64, copy=False) + offset:
                obj.write(f"f {a}/{a} {b}/{b} {d}/{d}\n")
            offset += len(mesh["vertices"])
            mtl.write(f"newmtl Mat_{name}\nKd 1 1 1\n")
            if mesh["texture"]:
                mtl.write(f"map_Kd {mesh['texture']}\n")
            mtl.write("\n")


def _nk(root, c, geometry):
    from scipy.spatial.transform import Rotation

    def animated(samples):
        def curve(values):
            keys = (f"x{t} {x:.12g}" for t, x in enumerate(values, c["first"]))
            return "{curve " + " ".join(keys) + "}"

        return "{" + " ".join(map(curve, samples.T)) + "}"

    w, h = c["width"], c["height"]
    a, b = c["aperture_mm"]
    dx, dy = c["offset_mm"]
    poses = np.asarray(c["world_from_camera"])
    angles = Rotation.from_matrix(poses[:, :3, :3]).as_euler("xyz")
    rotations = np.rad2deg(np.unwrap(angles, axis=0))
    # Classic Camera2 normalizes both window offsets to half the horizontal aperture.
    with (root / "scene.nk").open("w", encoding="utf-8") as s:
        s.write(f"""Root {{
 inputs 0
 first_frame {c['first']}
 last_frame {c['last']}
 fps {c['fps']}
 format "{w} {h} 0 0 {w} {h} {c['pixel_aspect']} Undistorted"
}}
Camera2 {{
 inputs 0
 name MatchmoveCamera
 rot_order XYZ
 translate {animated(poses[:, :3, 3])}
 rotate {animated(rotations)}
 focal {c['focal_mm']}
 haperture {a}
 vaperture {b}
 win_translate {{{2*dx/a} {2*dy/a}}}
 near {c['near']}
 far {c['far']}
 xpos 0
 ypos 0
}}
""")
        if geometry:
            s.write(f"""ReadGeo2 {{
 inputs 0
 name MatchmoveGeometry
 file "\\[file dirname \\[value root.name]]/{geometry}"
 xpos 200
 ypos 0
}}
""")


def append_lens_nodes(root, first, last, animated, plates):
    """Expose the two ST maps with empty source sockets beside the camera."""
    first, last = int(first), int(last)

    def read(name, path, x):
        # Defer Tcl expression evaluation until Nuke knows the script location.
        stream.write(rf"""Read {{
 inputs 0
 file "\[file dirname \[value root.name]]/{path}"
 first {first}
 last {last}
 origfirst {first}
 origlast {last}
 raw true
 name {name}
 xpos {x}
 ypos 0
}}
""")

    with (Path(root) / "scene.nk").open("a", encoding="utf-8") as stream:
        suffix = ".####.exr" if animated else ".exr"
        for x, direction, label in (
            (440, "Undistort", "Original plate to overscan"),
            (700, "Redistort", "Overscan to original gate"),
        ):
            read(f"Read{direction}Map", direction.lower() + suffix, x)
            # Nuke consumes the map followed by src. Push an explicit empty src
            # so neither a camera nor the previous branch can become its input.
            stream.write(f"""push 0
STMap {{
 inputs 2
 channels all
 uv rgb
 name {direction}
 label "{label} - connect src"
 xpos {x}
 ypos 160
}}
""")
        if plates:
            read("UndistortedPlate", "plates/plate.####.exr", 940)


_HOUDINI = '''"""Run via runpy.run_path in Houdini. The scene includes a native USD camera."""
from pathlib import Path
import hou


def load():
    path = (Path(__file__).resolve().parent / "scene.usda").as_posix()
    stage = hou.node("/stage")
    node = stage.createNode("sublayer", "rotoisfun_matchmove")
    try:
        # Keep spaces and expression metacharacters in filesystem paths literal.
        node.parm("filepath1").set(path.replace("$", r"\\$").replace(chr(96), r"\\`"))
        node.moveToGoodPosition()
        node.setDisplayFlag(True)
        usd = node.stage()
        camera = "/Matchmove/Camera"
        if not usd or not usd.GetPrimAtPath(camera):
            raise RuntimeError("Could not import scene.usda: " + str(node.errors()))
        print("Matchmove loaded", node.path(), camera, usd.GetStartTimeCode(),
              usd.GetEndTimeCode(), usd.GetTimeCodesPerSecond(), "fps")
        return node
    except Exception:
        node.destroy()
        raise


matchmove = load()
'''


def _blender_files(root, c, meshes):
    # Exchange opaque numeric arrays rather than interpolating data into code.
    folder = root / "blender_data"
    folder.mkdir()
    entries = []
    for i, m in enumerate(meshes):
        entry = dict(
            name=m["name"], texture=m["texture"], visible=m["visible"], animated=m["samples"] is not None
        )
        entries.append(entry)
        np.savez(folder / f"mesh_{i}.npz", vertices=m["vertices"] * _AXES, faces=m["faces"], uv=m["uv"])
        if entry["animated"]:
            for t, vertices in enumerate(m["samples"]):
                np.save(folder / f"mesh_{i}_{t}.npy", vertices * _AXES, allow_pickle=False)
    (folder / "scene.json").write_text(
        json.dumps(dict(camera=c, meshes=entries), allow_nan=False), encoding="utf-8"
    )


def _native(root, blender, formats):
    script = Path(__file__).with_name("mm_blender.py").resolve()
    cmd = [
        str(blender),
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
        "--python",
        str(script),
        "--",
        "--rif-build",
        str(root.resolve()),
        *sorted(formats),
    ]
    # Only the trusted worker script is run. Temp files and textures are data.
    with tempfile.TemporaryFile() as log:
        proc = subprocess.run(
            cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, check=False
        )
        if proc.returncode:
            log.seek(max(0, log.tell() - 1500))
            raise ValueError("Blender export failed: " + log.read().decode("utf-8", "replace"))
    for fmt in formats:
        path = root / ("scene." + fmt)
        if not path.is_file() or path.stat().st_size < 32:
            raise ValueError(f"Blender failed to produce {path.name}")


def export(root, poses, K, width, height, first, fps, meshes, *, formats, blender, sensor_width, emit):
    """Export a solved shot into an otherwise private staging directory."""
    root = Path(root)
    c = _camera(poses, K, width, height, first, fps, sensor_width)
    meshes = list(_checked(root, meshes, len(poses)))
    requested = set(formats)
    supported = {"usd", "obj", "nk", "houdini", "blender", "blend", "abc", "materialx"}
    if not requested <= supported:
        raise ValueError("Unknown format: " + ", ".join(sorted(requested - supported)))
    materialx = "materialx" in requested
    if materialx and not any(m["texture"] for m in meshes):
        raise ValueError("MaterialX export needs reconstructed textured geometry")
    native = requested & {"abc", "blend"}
    if native and not (blender and Path(blender).is_absolute() and Path(blender).is_file()):
        raise ValueError(
            "Native .blend and .abc exports require an operator-configured Blender executable"
        )
    files = {}
    if requested & {"usd", "houdini", "materialx"}:
        emit("Writing USD scene")
        _usd(root, c, meshes, materialx)
        files["usd"] = "scene.usda"
    if materialx:
        emit("Writing MaterialX looks")
        mm_materialx.write_document(root / "looks.mtlx", meshes)
        files["materialx"] = "looks.mtlx"
    if "houdini" in requested:
        (root / "scene_houdini.py").write_text(_HOUDINI, encoding="utf-8")
        files["houdini"] = "scene_houdini.py"
    if "obj" in requested or ("nk" in requested and meshes and "abc" not in requested):
        if not meshes:
            raise ValueError("OBJ export needs reconstructed geometry")
        emit("Writing textured OBJ reference")
        _obj(root, meshes)
        files.update(obj="scene.obj", mtl="scene.mtl")
    if "nk" in requested:
        _nk(root, c, ("scene.abc" if "abc" in native else "scene.obj") if meshes else None)
        files["nk"] = "scene.nk"
    if "blender" in requested or native:
        emit("Writing Blender inputs")
        _blender_files(root, c, meshes)
        if "blender" in requested:
            shutil.copyfile(Path(__file__).with_name("mm_blender.py"), root / "scene_blender.py")
            files.update(blender="scene_blender.py", blender_data="blender_data")
        if native:
            emit("Building native Blender exports")
            _native(root, blender, native)
            files.update({fmt: "scene." + fmt for fmt in native})
            if "blender" not in requested:
                shutil.rmtree(root / "blender_data")
    return dict(
        files=files,
        camera_frames=len(poses),
        pixel_aspect=c["pixel_aspect"],
        sensor_mm=c["aperture_mm"],
        focal_mm=c["focal_mm"],
        film_offset_mm=c["offset_mm"],
        meshes=len(meshes),
        animated_meshes=sum(m["samples"] is not None for m in meshes),
        obj_static_reference="obj" in files,
    )
