"""Opt-in MaterialX interchange and validation against the real shader library."""

import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

AVAILABLE = all(find_spec(name) for name in ("numpy", "cv2"))
if AVAILABLE:
    import cv2
    import numpy as np


@unittest.skipUnless(AVAILABLE, "needs NumPy and OpenCV")
class MatchmoveMaterialX(unittest.TestCase):
    def setUp(self):
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "helpers"), *sys.path]):
            import mm_export
        self.export = mm_export.export
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "staging"
        (self.root / "projections").mkdir(parents=True)
        self.alpha = np.array([[0, 64], [128, 255]], np.uint8)
        self.poses = np.tile(np.eye(4), (3, 1, 1))
        self.poses[:, 0, 3] = [0, 0.25, 0.5]
        self.K = np.array([[440, 0, 335.5], [0, 660, 169.5], [0, 0, 1.0]])
        vertices = np.array([[-1, -1, 5], [-1, 1, 5], [1, -1, 5]], np.float32)
        faces = np.array([[0, 1, 2]], np.int32)
        uv = np.array([[0, 1], [0, 0], [1, 1]], np.float32)
        base = {"vertices": vertices, "faces": faces, "uv": uv}
        self.meshes = []
        for name in ("background", "actor"):
            texture = f"projections/{name}.png"
            image = np.full((2, 2, 4), 200, np.uint8)
            image[:, :, 3] = self.alpha if name == "actor" else 255
            self.assertTrue(cv2.imwrite(str(self.root / texture), image))
            self.meshes.append(dict(base, name=name, texture=texture))
        self.meshes[1].update(
            samples=np.array([vertices + [0, -t, -2] for t in range(3)]),
            visible=[True, True, False],
        )
        self.meshes.append(dict(base, name="untextured"))

    def publish(self, formats):
        info = self.export(
            self.root,
            self.poses,
            self.K,
            640,
            360,
            1001,
            24,
            self.meshes,
            formats=formats,
            blender=None,
            sensor_width=36,
            emit=lambda _: None,
        )
        self.root = self.root.rename(self.root.with_name("published shot"))
        return info

    def test_materialx_requires_textures(self):
        for meshes in ([], [self.meshes[-1]]):
            with self.subTest(meshes=len(meshes)):
                self.meshes = meshes
                with self.assertRaisesRegex(ValueError, "MaterialX.*textured geometry"):
                    self.publish(["materialx"])
                self.assertFalse((self.root / "scene.usda").exists())
                self.assertFalse((self.root / "looks.mtlx").exists())

    @unittest.skipUnless(find_spec("pxr"), "needs USD Python bindings")
    def test_usd_render_contexts_and_bindings(self):
        from pxr import Usd, UsdGeom, UsdShade

        info = self.publish(["materialx"])
        self.assertEqual(info["files"], {"usd": "scene.usda", "materialx": "looks.mtlx"})
        self.assertEqual(info["animated_meshes"], 1)
        stage = Usd.Stage.Open(str(self.root / info["files"]["usd"]))
        self.assertEqual(stage.GetStartTimeCode(), 1001)
        self.assertEqual(stage.GetEndTimeCode(), 1003)
        self.assertEqual(stage.GetTimeCodesPerSecond(), 24)
        camera = UsdGeom.Camera.Get(stage, "/Matchmove/Camera")
        self.assertAlmostEqual(camera.GetFocalLengthAttr().Get(), 0.2475)
        np.testing.assert_allclose(
            camera.ComputeLocalToWorldTransform(1003).ExtractTranslation(), [0.5, 0, 0]
        )
        actor = UsdGeom.Mesh.Get(stage, "/Matchmove/Geometry/actor")
        self.assertEqual(actor.GetPointsAttr().GetTimeSamples(), [1001, 1002, 1003])
        np.testing.assert_allclose(actor.GetPointsAttr().Get(1002)[0], [-1, 2, -3])
        self.assertEqual(actor.GetVisibilityAttr().Get(1003), "invisible")

        def connected(shader, port, node, output="out"):
            source, name, _ = shader.GetInput(port).GetConnectedSource()
            self.assertEqual(source.GetPrim().GetName(), node)
            self.assertEqual(name, output)
            return UsdShade.Shader(source.GetPrim())

        for mesh in self.meshes[:2]:
            with self.subTest(mesh=mesh["name"]):
                name = mesh["name"]
                geom = stage.GetPrimAtPath(f"/Matchmove/Geometry/{name}")
                st = UsdGeom.PrimvarsAPI(geom).GetPrimvar("st")
                self.assertEqual(st.GetInterpolation(), "vertex")
                np.testing.assert_allclose(st.Get(), mesh["uv"])
                material, _ = UsdShade.MaterialBindingAPI(geom).ComputeBoundMaterial()
                self.assertEqual(str(material.GetPath()), f"/Matchmove/Looks/Mat_{name}")
                surface, output, _ = material.ComputeSurfaceSource("mtlx")
                self.assertEqual(surface.GetIdAttr().Get(), "ND_standard_surface_surfaceshader")
                self.assertEqual(output, "out")
                for port, value in (("base", 0), ("specular", 0), ("emission", 1)):
                    self.assertEqual(surface.GetInput(port).Get(), value)
                rgb = connected(surface, "emission_color", "MxColor")
                self.assertEqual(connected(surface, "base_color", "MxColor").GetPath(), rgb.GetPath())
                self.assertEqual(rgb.GetIdAttr().Get(), "ND_image_color3")
                opacity = connected(surface, "opacity", "MxOpacity")
                self.assertEqual(opacity.GetIdAttr().Get(), "ND_convert_float_color3")
                alpha = connected(opacity, "in", "MxAlpha")
                self.assertEqual(alpha.GetIdAttr().Get(), "ND_extract_color4")
                self.assertEqual(alpha.GetInput("index").Get(), 3)
                rgba = connected(alpha, "in", "MxAlphaImage")
                self.assertEqual(rgba.GetIdAttr().Get(), "ND_image_color4")

                for image, space in ((rgb, "srgb_texture"), (rgba, "none")):
                    file = image.GetInput("file")
                    self.assertEqual(file.GetAttr().GetColorSpace(), space)
                    self.assertEqual(Path(file.Get().resolvedPath), self.root / mesh["texture"])
                    uv = connected(image, "texcoord", "MxUV")
                    self.assertEqual(uv.GetIdAttr().Get(), "ND_geompropvalue_vector2")
                    self.assertEqual(uv.GetInput("geomprop").Get(), "st")
                preview, _, _ = material.ComputeSurfaceSource()
                self.assertEqual(preview.GetIdAttr().Get(), "UsdPreviewSurface")
                preview_image = connected(preview, "emissiveColor", "Image", "rgb")
                self.assertEqual(
                    connected(preview, "opacity", "Image", "a").GetPath(), preview_image.GetPath()
                )
        untextured = stage.GetPrimAtPath("/Matchmove/Geometry/untextured")
        self.assertFalse(UsdShade.MaterialBindingAPI(untextured).ComputeBoundMaterial()[0])
        np.testing.assert_array_equal(
            cv2.imread(str(self.root / self.meshes[1]["texture"]), cv2.IMREAD_UNCHANGED)[:, :, 3],
            self.alpha,
        )

    @unittest.skipUnless(find_spec("MaterialX"), "needs MaterialX Python bindings and standard library")
    def test_standalone_document(self):
        import MaterialX as mx

        # A legal mesh name may also match a shader suffix. All graph nodes and
        # materials must remain distinct in the flat standalone document.
        textured = self.meshes[:2] + [dict(self.meshes[0], name="actor_MxUV")]
        self.meshes.append(textured[-1])
        info = self.publish(["materialx"])
        doc = mx.createDocument()
        mx.readFromXmlFile(doc, str(self.root / info["files"]["materialx"]))
        lib = mx.createDocument()
        self.assertTrue(
            mx.loadLibraries(mx.getDefaultDataLibraryFolders(), mx.getDefaultDataSearchPath(), lib)
        )
        doc.importLibrary(lib)
        valid, message = doc.validate()
        self.assertTrue(valid, message)
        assignments = {
            item.getMaterial(): item.getGeom() for item in doc.getLook("Matchmove").getMaterialAssigns()
        }
        self.assertEqual(
            assignments,
            {f"Mat_{mesh['name']}": f"/Matchmove/Geometry/{mesh['name']}" for mesh in textured},
        )

        def connected(node, port, category):
            source = node.getInput(port).getConnectedNode()
            self.assertIsNotNone(source)
            self.assertEqual(source.getCategory(), category)
            return source

        search = mx.FileSearchPath(str(self.root))
        for mesh in textured:
            with self.subTest(mesh=mesh["name"]):
                material = doc.getNode(f"Mat_{mesh['name']}")
                self.assertEqual(material.getCategory(), "surfacematerial")
                surface = connected(material, "surfaceshader", "standard_surface")
                self.assertEqual(surface.getInputValue("emission"), 1)
                self.assertEqual(surface.getInputValue("base"), 0)
                self.assertEqual(surface.getInputValue("specular"), 0)
                rgb = connected(surface, "emission_color", "image")
                self.assertEqual(connected(surface, "base_color", "image"), rgb)
                opacity = connected(surface, "opacity", "convert")
                alpha = connected(opacity, "in", "extract")
                self.assertEqual(alpha.getInputValue("index"), 3)
                rgba = connected(alpha, "in", "image")
                self.assertEqual(rgba.getType(), "color4")
                self.assertEqual(rgb.getType(), "color3")
                for image, space in ((rgb, "srgb_texture"), (rgba, "none")):
                    file = image.getInput("file")
                    self.assertEqual(file.getColorSpace(), space)
                    resolved = search.find(mx.FilePath(file.getValueString()))
                    self.assertEqual(Path(resolved.asString()), self.root / mesh["texture"])
                    uv = connected(image, "texcoord", "geompropvalue")
                    self.assertEqual(uv.getInputValue("geomprop"), "st")

        # Shader generation exercises the library's color transforms as well as
        # graph validation. In particular, alpha must need no color transform.
        if not all(
            find_spec(name) for name in ("MaterialX.PyMaterialXGenGlsl", "MaterialX.PyMaterialXGenShader")
        ):
            return
        import MaterialX.PyMaterialXGenGlsl as glsl
        import MaterialX.PyMaterialXGenShader as gen

        generator = glsl.GlslShaderGenerator.create()
        context = gen.GenContext(generator)
        context.registerSourceCodeSearchPath(mx.getDefaultDataSearchPath())
        cms = gen.DefaultColorManagementSystem.create(generator.getTarget())
        cms.loadLibrary(lib)
        generator.setColorManagementSystem(cms)
        context.getOptions().targetColorSpaceOverride = "lin_rec709"
        shader = generator.generate("actor", doc.getNode("Mat_actor"), context)
        self.assertTrue(shader.getSourceCode(gen.PIXEL_STAGE))

    def test_plain_usd_is_unchanged(self):
        info = self.publish(["usd"])
        self.assertEqual(info["files"], {"usd": "scene.usda"})
        self.assertFalse((self.root / "looks.mtlx").exists())
        if find_spec("pxr"):
            from pxr import Usd, UsdShade

            stage = Usd.Stage.Open(str(self.root / info["files"]["usd"]))
            material = UsdShade.Material.Get(stage, "/Matchmove/Looks/Mat_actor")
            self.assertFalse(material.GetSurfaceOutput("mtlx"))
            self.assertEqual(material.ComputeSurfaceSource()[0].GetIdAttr().Get(), "UsdPreviewSurface")


if __name__ == "__main__":
    unittest.main()
