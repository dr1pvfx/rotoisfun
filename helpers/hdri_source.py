"""Read original plate samples for lighting, bypassing the SDR inference view."""

import math
import os
import re
from pathlib import Path

import numpy as np
import OpenImageIO as oiio
import PyOpenColorIO as ocio

import grade_exr
import grade_prep as prep
from grade_prep import require
import model_color
import model_display
import ocio_plate
import source_render


LINEAR = "Linear Rec.709 (sRGB)"


def _processor(cfg, decision):
    """Keep scene values signed and unbounded. Display light is only a proxy."""
    kind = decision["kind"]
    if kind == "scene":
        name = decision["input_space"]
        require(cfg.getColorSpace(name).getReferenceSpaceType() == ocio.REFERENCE_SPACE_SCENE,
                "Unsupported display encoding. Specify a supported input_space")
        cpu, info = ocio_plate.processor_for(cfg, dict(input_space=name, target_space=LINEAR))
        return cpu, dict(info, signal="scene")

    # Use the same display EOTFs and D65 matrix as model_display, without
    # applying its SDR shoulder, gamut compression or final display encoding.
    style = "DISPLAY - CIE-XYZ-D65_to_" + model_display._INPUTS[kind][1]
    group = ocio.GroupTransform(transforms=[
        ocio.BuiltinTransform(style=style, direction=ocio.TRANSFORM_DIR_INVERSE),
        ocio.MatrixTransform(matrix=model_display._XYZ_TO_709),
    ])
    proc = ocio.Config.CreateRaw().getProcessor(group)
    hdr = kind in ("pq2020", "hlg2020")
    info = dict(target_space=LINEAR, processor_cache_id=proc.getCacheID(),
                signal="hdr_display" if hdr else "sdr_display")
    if hdr:
        info.update(nits_per_unit=100, reference_peak_nits=1000 if kind == "hlg2020" else 10000)
    return proc.getDefaultCPUProcessor(), info


def _frame(number):
    require(type(number) is int and -10_000_000 <= number <= 100_000_000, "Invalid source frame")
    return number


class Source:
    """One uncut shot with consistent frame geometry, precision and encoding."""

    def __init__(self, req):
        oiio.attribute("try_all_readers", 0)
        base = Path(os.getenv("ROTOISFUN_ROOT", os.getcwd())).resolve(strict=True)
        project = req.get("roto")
        self.first = _frame(req.get("first") or 0)
        self.last = req.get("last")
        self.rows = self.stills = self.seq = None
        manifest = None
        require(bool(req.get("source")) != bool(req.get("stills")), "Choose source or ordered stills")
        if req.get("stills"):
            require(not project and isinstance(req["stills"], list), "Expected an ordered still list")
            self.stills = [base / name for name in req["stills"]]
            require(self.first == 0 and self.last in (None, len(self.stills) - 1),
                    "Ordered stills use frames 0 through the final list index")
            self.last = len(self.stills) - 1
        else:
            self.seq = prep.pattern(base, req["source"])
            if project:
                self.rows, manifest = source_render.checked_mapping(
                    dict(project, first=self.first, last=_frame(self.last)), self.seq[0],
                    return_manifest=True,
                )
        self.alpha = (manifest or {}).get("alpha")
        require(self.alpha in (None, "ignore", "straight", "associated"), "Invalid source alpha mode")
        path = self._path(self.first)
        self.movie = path.suffix.lower() in prep.MOVIES
        if self.movie:
            self._movie(path, project)
        else:
            self._images(path, project)
        self.width, self.height = self.meta["width"], self.meta["height"]
        self.pixel_aspect = self.meta["pixel_aspect"]
        require(math.isfinite(self.pixel_aspect) and self.pixel_aspect > 0, "Invalid pixel aspect")
        if project:
            require((self.width, self.height) == (project["width"], project["height"]),
                    "Original and project dimensions differ")
        self._color(req, manifest)

    def _movie(self, path, project):
        require(not self.stills and not (self.seq[1] and not self.rows), "Use one movie source")
        self.meta = prep.probe_movie(path)
        prep.check_window(self.meta["display_window"])
        self.meta["color_tags"] = model_color.movie_tags(self.meta)
        start = self.first - (project["project_first"] if project else 0)
        if self.rows:
            start = self.rows[0]["decode_index"]
            require(all(row["input"] == str(path) and row["decode_index"] == start + i
                        and row["display_window"] == self.meta["display_window"]
                        and row["pixel_aspect"] == self.meta["pixel_aspect"]
                        for i, row in enumerate(self.rows)), "Invalid movie mapping")
        self.start = prep.integer(start, "movie decode index")
        count = self.meta["count"]
        if self.last is None:
            require(count, "Set last for a movie with unknown frame count")
            self.last = count - 1
        length = _frame(self.last) - self.first + 1
        require(0 < length <= prep.MAX and (not count or start + length <= count),
                "Invalid movie frame range")

    def _images(self, path, project):
        if self.last is None:
            require(not self.seq[1], "Set last for a numbered sequence")
            self.last = self.first
        require(0 <= _frame(self.last) - self.first < prep.MAX, "Invalid source frame range")
        require(project or self.stills or self.seq[1] or self.last == self.first,
                "Use a numbered sequence for multiple stills")
        row = self.rows[0] if self.rows else {}
        self.meta = prep.inspect_image(path, row.get("subimage", 0))
        channels = row.get("channels", "RGB")
        require(set(channels).issubset(self.meta["names"]), "Missing source RGB channels")
        # Validate all members at preflight, then check paths again at decode.
        if self.stills or self.seq[1]:
            for n in range(self.first + 1, self.last + 1):
                require(self._path(n).suffix.lower() in prep.IMAGES, "Expected an image sequence")

    def _color(self, req, manifest):
        config_name = req.get("config")
        if manifest and not config_name:
            config_name = manifest.get("config")
            # A manifest cannot select a local file or introduce a new search path.
            if config_name and not config_name.startswith("ocio://"):
                require(config_name == os.getenv("ROTOISFUN_OCIO_CONFIG"),
                        "Start with the original --ocio-config or choose an explicit config")
                config_name = "show"
        cfg, config = prep.manage(dict(config=config_name or "ocio://studio-config-latest"))
        mapped = manifest and not (req.get("input_space") or req.get("display_ready"))
        if mapped:
            req = dict(req, input_space=manifest["model_view"]["input_space"])
        if (req.get("input_space") or "").lower() == "linear":
            req = dict(req, input_space=LINEAR)
        decision = model_color.decide(cfg, req, self.meta["color_tags"])
        if mapped:
            decision["resolved_by"] = "plate manifest: " + manifest["model_view"]["resolved_by"]
        self.cpu, transform = _processor(cfg, decision)
        self.sdr = transform["signal"] == "sdr_display"
        tags = self.meta["color_tags"]
        integer = (not re.search(r"f(16|32)(le|be)$", tags["pix_fmt"]) if self.movie
                   else tags["samples"].startswith(("uint", "int")))
        self.bounded = self.sdr or integer
        self.info = dict(width=self.width, height=self.height, pixel_aspect=self.pixel_aspect,
                         first=self.first, last=self.last, movie=self.movie,
                         mapped_original=bool(manifest), **config, **decision)
        if self.movie:
            self.info["decode_start"] = self.start
        self.info.update(transform)

    def _path(self, frame):
        if self.stills:
            path = prep.local(self.stills[frame])
        elif self.rows:
            path = prep.local(self.rows[frame - self.first]["input"])
        else:
            path = prep.file_at(self.seq, frame)
        require(path.suffix.lower() in prep.IMAGES | prep.MOVIES.keys(), "Unsupported source container")
        require(not (path.parent / ".rotoisfun-proxy").exists(),
                "Use the original plate for lighting, not a model proxy")
        return path

    def fingerprint(self):
        stop = self.first if self.movie else self.last
        return prep.file_stamp((f, self._path(f)) for f in range(self.first, stop + 1))

    def _decode(self, stride):
        if self.movie:
            end = self.start + self.last - self.first
            samples = prep.movie_frames(self._path(self.first), self.meta, self.start, end)
            for i, pixels in enumerate(samples):
                if i % stride == 0:
                    yield self.first + i, pixels, self.meta
            return
        previous = None
        for n in range(self.first, self.last + 1, stride):
            row = self.rows[n - self.first] if self.rows else {}
            pixels, info, _ = grade_exr.read_source(
                self._path(n), subimage=row.get("subimage", 0), channels=row.get("channels"),
                color_reader=model_color.image_tags,
            )
            if row:
                require(all(info[k] == row[k] for k in ("display_window", "data_window",
                                                         "part", "pixel_aspect")),
                        f"Plate geometry or part changed at frame {n}")
            layout = [info[k] for k in ("channels", "part", "unassociated")]
            require(all(info[k] == self.meta[k] for k in ("display_window", "pixel_aspect", "color_tags"))
                    and (previous is None or layout == previous),
                    f"Geometry, channels or color metadata changed at frame {n}. Split the shot")
            previous = layout
            yield n, pixels, info

    def frames(self, stride=1):
        """Yield frame number, straight linear RGB, coverage and straight encoded RGB."""
        require(type(stride) is int and stride > 0, "Invalid source stride")
        for n, pixels, info in self._decode(stride):
            levels = np.ascontiguousarray(pixels[:, :, :3])
            if pixels.shape[2] == 4 and self.alpha != "ignore":
                alpha = np.ascontiguousarray(pixels[:, :, 3])
                require(alpha.min() >= 0 and alpha.max() <= 1, f"Invalid source alpha at frame {n}")
                if self.alpha != "straight" and not info["unassociated"]:
                    with np.errstate(over="raise", invalid="raise"):
                        np.divide(levels, alpha[:, :, None], out=levels, where=alpha[:, :, None] > 0)
            else:
                alpha = np.ones(pixels.shape[:2], np.float32)
            if not self.movie:
                # Missing EXR data-window pixels are unobserved, even for an RGB plate.
                levels = prep.canvas(levels, info)
                alpha = prep.canvas(alpha, info)
            require(np.isfinite(levels).all(), f"Non-finite source at frame {n}")
            linear = levels.copy()
            self.cpu.applyRGB(linear)
            require(np.isfinite(linear).all(), f"Non-finite linear light at frame {n}")
            linear[alpha == 0] = 0
            yield n, linear, alpha, levels
