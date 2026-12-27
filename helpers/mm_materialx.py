"""Write portable MaterialX looks from the validated projection meshes."""

import json
from typing import NamedTuple
from xml.etree import ElementTree as ET


class _Input(NamedTuple):
    name: str
    type: str
    value: str = ""
    source: str = ""
    colorspace: str = ""


class _Node(NamedTuple):
    name: str
    category: str
    type: str
    nodedef: str
    inputs: tuple


def _nodes(texture):
    # Keep both the embedded and standalone representations on the same graph.
    # The baked projection is emissive, with a base color available for relighting.
    sampling = (
        _Input("texcoord", "vector2", source="MxUV"),
        _Input("uaddressmode", "string", "clamp"),
        _Input("vaddressmode", "string", "clamp"),
    )
    return (
        _Node(
            "MxUV",
            "geompropvalue",
            "vector2",
            "ND_geompropvalue_vector2",
            (_Input("geomprop", "string", "st"),),
        ),
        _Node(
            "MxColor",
            "image",
            "color3",
            "ND_image_color3",
            (_Input("file", "filename", texture, colorspace="srgb_texture"), *sampling),
        ),
        # Opacity comes from the untouched fourth channel. MaterialX uses "none"
        # to disable color management, including when a working space is set.
        _Node(
            "MxAlphaImage",
            "image",
            "color4",
            "ND_image_color4",
            (_Input("file", "filename", texture, colorspace="none"), *sampling),
        ),
        _Node(
            "MxAlpha",
            "extract",
            "float",
            "ND_extract_color4",
            (_Input("in", "color4", source="MxAlphaImage"), _Input("index", "integer", "3")),
        ),
        _Node(
            "MxOpacity",
            "convert",
            "color3",
            "ND_convert_float_color3",
            (_Input("in", "float", source="MxAlpha"),),
        ),
        _Node(
            "MxSurface",
            "standard_surface",
            "surfaceshader",
            "ND_standard_surface_surfaceshader",
            (
                _Input("base", "float", "0"),
                _Input("base_color", "color3", source="MxColor"),
                _Input("specular", "float", "0"),
                _Input("emission", "float", "1"),
                _Input("emission_color", "color3", source="MxColor"),
                _Input("opacity", "color3", source="MxOpacity"),
            ),
        ),
    )


_USD_TYPES = {
    "filename": "asset",
    "string": "string",
    "integer": "int",
    "float": "float",
    "vector2": "float2",
    "color3": "color3f",
    "color4": "color4f",
    "surfaceshader": "token",
}


def write_usd(stream, base, texture):
    """Author the MaterialX render context inside an existing USD Material."""
    stream.write(f"            token outputs:mtlx:surface.connect = <{base}/MxSurface.outputs:out>\n")
    for node in _nodes(texture):
        stream.write(f'''            def Shader "{node.name}"
            {{
                uniform token info:id = "{node.nodedef}"
''')
        for port in node.inputs:
            attr = f"                {_USD_TYPES[port.type]} inputs:{port.name}"
            if port.source:
                stream.write(f"{attr}.connect = <{base}/{port.source}.outputs:out>\n")
                continue
            if port.type == "filename":
                value = f"@./{port.value}@"
            elif port.type == "string":
                value = json.dumps(port.value)
            else:
                value = port.value
            stream.write(f"{attr} = {value}")
            if port.colorspace:
                stream.write(f' (colorSpace = "{port.colorspace}")')
            stream.write("\n")
        stream.write(f"                {_USD_TYPES[node.type]} outputs:out\n            }}\n")


def write_document(path, meshes):
    """Write a standalone document using only standard MaterialX node definitions."""
    doc = ET.Element("materialx", version="1.38")
    for mesh in meshes:
        if not mesh["texture"]:
            continue
        name = f"Mat_{mesh['name']}"
        # Node names have their own prefix, so a mesh named e.g. actor_MxUV
        # cannot collide with the UV node for the mesh named actor.
        prefix = f"Nodes_{mesh['name']}_"
        for node in _nodes(mesh["texture"]):
            element = ET.SubElement(
                doc, node.category, name=prefix + node.name, type=node.type, nodedef=node.nodedef
            )
            for port in node.inputs:
                attrs = {"name": port.name, "type": port.type}
                if port.source:
                    attrs["nodename"] = prefix + port.source
                else:
                    attrs["value"] = port.value
                if port.colorspace:
                    attrs["colorspace"] = port.colorspace
                ET.SubElement(element, "input", attrs)
        material = ET.SubElement(
            doc, "surfacematerial", name=name, type="material", nodedef="ND_surfacematerial"
        )
        ET.SubElement(
            material, "input", name="surfaceshader", type="surfaceshader", nodename=prefix + "MxSurface"
        )
    look = ET.SubElement(doc, "look", name="Matchmove")
    for mesh in meshes:
        if mesh["texture"]:
            name = mesh["name"]
            ET.SubElement(
                look,
                "materialassign",
                name=f"Assign_{name}",
                material=f"Mat_{name}",
                geom=f"/Matchmove/Geometry/{name}",
            )
    ET.indent(doc, space="  ")
    ET.ElementTree(doc).write(path, encoding="utf-8", xml_declaration=True)
