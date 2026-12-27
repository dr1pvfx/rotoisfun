"""Run in a fresh NukeX terminal process on smoke_smart_vectors.py --keep output."""

from pathlib import Path
import math
import sys
import tempfile

import nuke


MOTION = [(0, 0), (2, 1), (6, 3), (12, 6), (20, 10)]  # Nuke Y up


def render_error(node, directory, reference):
    path = str(directory / "check.%04d.exr")
    writer = nuke.nodes.Write(inputs=[node], file=path, file_type="exr", channels="rgba")
    writer["datatype"].setValue("32 bit float")
    nuke.execute(writer, 1001, 1005)
    read = nuke.nodes.Read(file=path, first=1001, last=1005, origfirst=1001, origlast=1005, raw=True)
    offsets = MOTION[reference - 1001]
    errors = []
    for frame, (tx, ty) in enumerate(MOTION, 1001):
        for x in (36, 37, 38, 51, 70, 93, 113, 114, 115):
            for y in (28, 29, 30, 43, 58, 75, 76, 77):
                at = (x + tx + 0.5, y + ty + 0.5, 1, 1, frame)
                dx = read.sample("red", *at) - (x + offsets[0])
                dy = read.sample("green", *at) - (y + offsets[1])
                errors.append(math.hypot(dx, dy))
    assert all(map(math.isfinite, errors))
    return sum(errors) / len(errors), sorted(errors)[341], max(errors)


def compare_factory(directory, vectors, vd, scratch):
    """Same synthetic plate, sampling grid and reference with stock SmartVector."""
    plate = nuke.nodes.Read(file=str(directory.parent / "master.%04d.exr"), first=1001, last=1005,
                            origfirst=1001, origlast=1005, raw=True)
    for matte in (False, True):
        source = nuke.nodes.SmartVector(inputs=[plate, vectors])
        if matte:
            source["matteChannel"].setValue("Matte Alpha")
            source["output"].setValue("Foreground")
            source["inpainting"].setValue(True)
        vd.setInput(0, source)
        vd["referenceFrame"].setValue(1003)
        vd["frameDistance"].setValue("4 frames")
        dest = scratch / f"native-{matte}"
        dest.mkdir()
        print("BASELINE", "matte" if matte else "default", "mean/p95/max", render_error(vd, dest, 1003))


def verify(directory):
    nuke.scriptClear()
    nuke.scriptOpen(str(directory / "smart_vectors.nk"))
    assert nuke.root()["fps"].value() == 25
    vectors = nuke.toNode("RotoIsFunVectors")
    assert vectors["raw"].value() and "smartvector_f04_v01.p_v" in vectors.channels()
    # Resolve relative to the generated script before saving a private test copy.
    assert Path(nuke.filename(vectors, nuke.REPLACE)).resolve().parent == directory
    vectors["file"].setValue(str(directory / "vectors.%04d.exr"))
    ramp = nuke.nodes.Expression(inputs=[nuke.nodes.Constant()], expr0="x", expr1="y", expr2="1", expr3="1")
    nuke.toNode("ReferenceArt").setInput(0, ramp)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "reopen.nk"
        nuke.scriptSaveAs(str(path))
        nuke.scriptClear()
        nuke.scriptOpen(str(path))
        vd, st = nuke.toNode("FollowSmartVectors"), nuke.toNode("FollowReferenceMap")
        v = nuke.toNode("RotoIsFunVectors")
        assert vd.input(0) == v and st.input(1) == v
        assert vd.input(1) == st.input(0).input(0) == nuke.toNode("ReferenceArt")
        assert vd["frameDistance"].value() == "4 frames" and vd["referenceFrame"].value() == 1003
        for node, ref, distance in [(st, 1003, None), (vd, 1003, 4), (vd, 1001, 4), (vd, 1005, 1)]:
            if distance:
                vd["referenceFrame"].setValue(ref)
                vd["frameDistance"].setValue("4 frames" if distance == 4 else "1 frame")
            dest = path.parent / f"{node.name()}-{ref}"
            dest.mkdir()
            mean, p95, peak = render_error(node, dest, ref)
            print("RESULT", nuke.NUKE_VERSION_STRING, directory.name, node.name(), ref, distance,
                  "360 samples mean/p95/max pixel error", mean, p95, peak)
            assert peak < 0.25, peak
        if directory.name == "master" and "--compare" in sys.argv:
            compare_factory(directory, v, vd, path.parent)
        nuke.scriptClear()


if __name__ == "__main__":
    for case in ("project", "master"):
        verify(Path(sys.argv[1]).resolve() / case)
