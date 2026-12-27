"""Import camera solves and write portable USD lighting for the aligned shot."""

import json
import os
from pathlib import Path

import numpy as np

from grade_prep import check_window, local, require


_LIMIT = 32 * 1024**2
# Change both world and camera axes between OpenCV and USD (Y up, -Z forward).
_AXES = np.diag([1., -1., -1.])


def _numbers(value, label):
    values = np.asarray(value)
    require(values.dtype.kind in "iuf" and np.isfinite(values).all(),
            f"Expected finite numbers for camera {label}")
    return values.astype(np.float64, copy=False)


def _scene_intrinsics(c):
    # Invert mm_export's physical filmback. The offset is measured from the
    # image edge, whereas the first pixel center in OpenCV is (0, 0).
    aperture = _numbers(c.get("aperture_mm"), "aperture")
    offset = _numbers(c.get("offset_mm"), "offset")
    focal = _numbers(c.get("focal_mm"), "focal length")
    require(aperture.shape == offset.shape == (2,) and focal.ndim == 0
            and np.all(aperture > 0) and focal > 0, "Invalid camera filmback")
    size = np.array([c["width"], c["height"]])
    px_per_mm = size / aperture
    fx, fy = focal * px_per_mm
    cx, cy = (size - 1) / 2 + [-1, 1] * offset * px_per_mm
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])


def _json(path):
    base = Path(os.getenv("ROTOISFUN_ROOT", os.getcwd()))
    with local(base / path).open("rb") as stream:
        raw = stream.read(_LIMIT + 1)
    require(len(raw) <= _LIMIT, "Matchmove JSON exceeds 32 MiB")
    document = json.loads(raw)
    require(isinstance(document, dict), "Expected a matchmove JSON object")
    return document


def _dimensions(c):
    require(isinstance(c, dict) and type(c.get("width")) is int and type(c.get("height")) is int,
            "Expected matchmove width and height")
    check_window([0, 0, c["width"], c["height"]])
    return c["width"], c["height"]


class _Poses:
    """Map a contiguous source range to OpenCV camera-to-world rotations."""

    def __init__(self, document, source, camera_first):
        # Never follow mesh, texture or other file references in scene.json.
        scene = "camera" in document
        c = document["camera"] if scene else document
        self.width, self.height = _dimensions(c)
        self.K = _scene_intrinsics(c) if scene else _numbers(c.get("K"), "K")
        require(self.K.shape == (3, 3) and np.isfinite(self.K).all()
                and min(self.K[0, 0], self.K[1, 1]) > 0 and not self.K[0, 1] and not self.K[1, 0]
                and np.allclose(self.K[2], [0, 0, 1]), "Invalid camera intrinsics K")

        poses = _numbers(c.get("world_from_camera" if scene else "poses"), "poses")
        require(poses.ndim == 3 and poses.shape[1:] == (4, 4) and len(poses)
                and np.allclose(poses[:, 3], [0, 0, 0, 1]), "Expected 4x4 camera-to-world poses")
        rotations = poses[:, :3, :3]
        require(np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-4)
                and np.allclose(np.linalg.det(rotations), 1, atol=1e-4),
                "Expected rigid camera-to-world poses without reflection or scale")

        first = c.get("first")
        require(type(first) is int, "Expected integer first camera frame")
        last = first + len(poses) - 1
        require("last" not in c or type(c["last"]) is int and c["last"] == last,
                "Camera frame range and pose count disagree")
        start = source.first if camera_first is None else camera_first
        require(type(start) is int, "Expected integer camera_first")
        stop = start + source.last - source.first
        require(first <= start <= stop <= last,
                f"Camera range {first}..{last} cannot cover {start}..{stop}. Check camera_first")
        selected = slice(start - first, stop - first + 1)
        self._first = source.first
        self._rotations = rotations[selected].copy()
        if scene:
            self._rotations = _AXES @ self._rotations @ _AXES
        self.info = dict(format="matchmove_scene" if scene else "opencv",
                         source_first=source.first, source_last=source.last,
                         camera_first=start, camera_last=stop)
        self.warnings = []
        centers = poses[selected, :3, 3]
        if not np.allclose(centers, centers[0], rtol=0, atol=1e-8):
            self.warnings.append(
                "Camera translation is ignored for distant lighting. "
                "Check for parallax on nearby objects and exclude them if needed."
            )

    def _index(self, frame):
        index = frame - self._first
        require(0 <= index < len(self._rotations), "Outside the selected camera range")
        return index

    def rotation(self, frame):
        return self._rotations[self._index(frame)].copy()


class Camera(_Poses):
    """Apply a camera JSON directly to an already undistorted plate."""

    def __init__(self, path, source, camera_first=None):
        super().__init__(_json(path), source, camera_first)
        require((self.width, self.height) == (source.width, source.height),
                "Camera dimensions must match the undistorted source raster")


class Matchmove(_Poses):
    """Pair a solved shot directory with its raw plate using undistort pull maps."""

    def __init__(self, directory, source, camera_first=None):
        self._directory = Path(directory)
        super().__init__(_json(self._directory / "solution.json"), source, camera_first)
        lens = _json(self._directory / "lens.json")
        self._raw = _dimensions(lens)
        require(self._raw == (source.width, source.height),
                "Matchmove lens dimensions must match the raw source raster")
        require(max(self.width, self.height, *self._raw) < 32767,
                "Matchmove raster is too large for OpenCV remap")
        require(isinstance(lens.get("keys", []), list), "Invalid matchmove lens keys")
        self._animated = bool(lens.get("keys"))
        self.info.update(format="matchmove", width=self.width, height=self.height,
                         animated_lens=self._animated)
        self._static = None
        for index in range(len(self._rotations) if self._animated else 1):
            self._read_map(index, header_only=True)

    def _read_map(self, index, *, header_only=False):
        import OpenImageIO as oiio
        import ocio_plate

        frame = self.info["camera_first"] + index
        suffix = f".{frame:04d}" if self._animated else ""
        base = Path(os.getenv("ROTOISFUN_ROOT", os.getcwd()))
        path = local(base / self._directory / f"undistort{suffix}.exr")
        with ocio_plate.open_image(path) as inp:
            spec = inp.spec()
            window = [0, 0, self.width, self.height]
            windows = ocio_plate.windows(spec)
            require(inp.format_name() == "openexr" and not spec.deep and spec.depth == 1
                    and spec.get_int_attribute("Orientation", 1) == 1
                    and window == windows["display_window"] == windows["data_window"]
                    and tuple(spec.channelnames[:2]) == ("R", "G")
                    and spec.channelformat(0) == spec.channelformat(1) == oiio.FLOAT,
                    f"Expected an undistort float EXR matching the solved camera at {frame}")
            if header_only:
                return
            xy = inp.read_image(0, 0, 0, 2, oiio.FLOAT)
            require(xy is not None, f"Could not read the undistort map at {frame}")
        # Lower-left normalized UV to top-left integer pixel centers. Preserve
        # coordinates outside the sensor for border and coverage decisions.
        xy[:, :, 1] = 1 - xy[:, :, 1]
        xy *= self._raw
        xy -= .5
        require(np.isfinite(xy).all(), f"Non-finite undistort map at {frame}")
        xy.setflags(write=False)
        return xy

    def map(self, frame):
        """Read-only HxWx2 float32 source pixel coordinates for cv.remap."""
        index = self._index(frame)
        if self._animated:
            return self._read_map(index)
        if self._static is None:
            self._static = self._read_map(0)
        return self._static


def _write_camera(stream, stage, source, K):
    import cv2 as cv

    # A nominal 36 mm filmback. USD uses tenths of a scene unit (meters here).
    w, h = source.width, source.height
    fx, fy = K[0][0], K[1][1]
    focal = .36 * fx / w
    dx = (w - 1) / 2 - K[0][2]
    dy = K[1][2] - (h - 1) / 2
    stream.write(f"""    def Camera "Camera"
    {{
        token projection = "perspective"
        float focalLength = {focal:.12g}
        float horizontalAperture = 0.36
        float verticalAperture = {focal * h / fy:.12g}
        float horizontalApertureOffset = {focal * dx / fx:.12g}
        float verticalApertureOffset = {focal * dy / fy:.12g}
        float2 clippingRange = (0.001, 1000000)
        quatd xformOp:orient.timeSamples = {{
""")
    # Stream measured frames only. Quaternion samples avoid shear when the
    # renderer interpolates between non-consecutive registration frames.
    previous = np.array([1., 0., 0., 0.])
    last = source.first - 1
    with local(stage / "frames.jsonl").open(encoding="utf-8") as log:
        for line in log:
            row = json.loads(line)
            frame = row["frame"]
            require(type(frame) is int and last < frame <= source.last,
                    "Expected ordered camera frames in the selected range")
            rotation = _numbers(row["world_from_camera"], "rotation")
            require(rotation.shape == (3, 3), "Expected a 3x3 camera rotation")
            vector = cv.Rodrigues(_AXES @ rotation @ _AXES)[0].ravel()
            angle = np.linalg.norm(vector)
            axis = vector / angle if angle else vector
            q = np.r_[np.cos(angle / 2), axis * np.sin(angle / 2)]
            if q @ previous < 0:
                q = -q
            stream.write(f"            {frame}: (" + ", ".join(f"{n:.15g}" for n in q) + "),\n")
            previous, last = q, frame
    require(last >= source.first, "Missing camera samples")
    stream.write("""        }
        uniform token[] xformOpOrder = ["xformOp:orient"]
    }
""")


def write_lighting(stage, source, K, alignment, fps):
    """Layer the relative environment texture and optional pan camera into USD."""
    stage = Path(stage)
    local(stage / "environment.exr")
    path = local(stage / "lighting.usda", output=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write("""#usda 1.0
(
    defaultPrim = "Lighting"
    upAxis = "Y"
    metersPerUnit = 1
""")
        if alignment == "auto":
            require(np.isfinite(fps) and fps > 0, "Invalid camera frame rate")
            stream.write(f"""    startTimeCode = {source.first}
    endTimeCode = {source.last}
    framesPerSecond = {fps}
    timeCodesPerSecond = {fps}
""")
        # USD latlong's center faces +Z. Turning the dome about Y points the
        # center toward camera forward (-Z) and image right toward +X.
        stream.write(""")
def Xform "Lighting"
{
    def DomeLight "Dome"
    {
        asset inputs:texture:file = @./environment.exr@
        token inputs:texture:format = "latlong"
        float xformOp:rotateY = 180
        uniform token[] xformOpOrder = ["xformOp:rotateY"]
    }
""")
        if alignment == "auto":
            _write_camera(stream, stage, source, K)
        stream.write("}\n")
    return path.name
