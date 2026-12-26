"""Local raster grading controls. Feed display RGB to one Beauty instance per shot."""

from importlib.util import find_spec
import os
from pathlib import Path


class Beauty:
    PEOPLE = ("person", "background", "hair", "face", "body_skin", "clothing", "accessories", "skin")
    BEAUTY = PEOPLE + ("face_skin", "lips", "mouth", "eyes", "eye_whites", "irises", "brows")
    _FILES = {"selfie": "selfie.tflite", "face": "face_landmarker.task", "rvm": "rvm.onnx"}
    _LABELS = ["background", "hair", "body-skin", "face-skin", "clothes", "others"]

    @classmethod
    def _path(cls, model):
        root = os.getenv("ROTOISFUN_GRADE_MODELS")
        path = os.getenv("ROTOISFUN_" + model.upper() + "_MODEL")
        if not path and not root:
            return None
        file = Path(path) if path else Path(root) / cls._FILES[model]
        if file.is_absolute() and file.is_file() and file.stat().st_size:
            return file.resolve()
        return None

    @classmethod
    def available(cls):
        """Discovery only. Construct the engine to check model signatures."""
        base = all(find_spec(name) is not None for name in ("numpy", "cv2", "mediapipe"))
        selfie = base and cls._path("selfie") is not None
        face = base and cls._path("face") is not None
        rvm = find_spec("onnxruntime") is not None and cls._path("rvm") is not None
        return dict(people=selfie, beauty=selfie and face, rvm=rvm, selfie=selfie, face=face)

    def __init__(self, preset="beauty"):
        if preset not in ("people", "beauty"):
            raise ValueError("Choose people or beauty")
        if not self.available()[preset]:
            raise ValueError("Missing grading dependencies or model files. See docs/grade-beauty.md")
        import cv2
        import mediapipe as mp
        import numpy as np
        from mediapipe.tasks.python import BaseOptions, vision

        self.cv, self.np, self.mp = cv2, np, mp
        self.preset = preset
        self.channels = self.BEAUTY if preset == "beauty" else self.PEOPLE
        self.segmenter = self.detector = self.rvm = None
        self.reset()
        try:
            self.segmenter = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=str(self._path("selfie"))),
                output_confidence_masks=True, output_category_mask=False))
            if list(self.segmenter.labels) != self._LABELS:
                raise ValueError("Expected the six-class MediaPipe Selfie Multiclass model")
            if preset == "beauty":
                self.detector = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(self._path("face"))),
                    num_faces=4, output_face_blendshapes=True))
            if self._path("rvm"):
                import onnxruntime as ort

                options = ort.SessionOptions()
                options.intra_op_num_threads = 2
                options.inter_op_num_threads = 1
                self.rvm = ort.InferenceSession(str(self._path("rvm")), options,
                                                providers=["CPUExecutionProvider"])
            elif os.getenv("ROTOISFUN_RVM_MODEL"):
                raise ValueError("Invalid ROTOISFUN_RVM_MODEL")
        except Exception:
            self.close()
            raise

    def reset(self):
        self.prev_frame = self.prev_small = self.prev_gray = self.prev_probs = None
        self.prev_fraction = self.states = None
        self.prev_faces = []
        self.qc = {}

    def close(self):
        for model in (self.detector, self.segmenter):
            if model is not None:
                model.close()
        self.detector = self.segmenter = self.rvm = None
        self.reset()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _image(self, rgb):
        return self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=self.np.ascontiguousarray(rgb))

    def _matte(self, rgb):
        cv, np = self.cv, self.np
        h, w = rgb.shape[:2]
        scale = min(1., 2048 / max(h, w))
        if scale < 1:
            rgb = cv.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))),
                            interpolation=cv.INTER_AREA)
        ratio = min(1., 480 / max(rgb.shape[:2]))
        if min(rgb.shape[:2]) * ratio < 1:
            raise ValueError("Aspect ratio too extreme for RVM")
        data = {"src": cv.dnn.blobFromImage(rgb, scalefactor=1/255),
                "downsample_ratio": np.array([ratio], np.float32)}
        warmup = self.states is None
        if warmup:
            self.states = [np.zeros((1, 1, 1, 1), np.float32) for _ in range(4)]
        for _ in range(4 if warmup else 1):
            data.update({f"r{i}i": state for i, state in enumerate(self.states, 1)})
            alpha, *states = self.rvm.run(["pha", "r1o", "r2o", "r3o", "r4o"], data)
            if (alpha.shape != (1, 1, *rgb.shape[:2]) or not np.isfinite(alpha).all()
                    or any(s.ndim != 4 or not np.isfinite(s).all() for s in states)):
                raise ValueError("Invalid RVM alpha or recurrent state")
            self.states = states
        alpha = cv.resize(alpha[0, 0], (w, h)) if scale < 1 else alpha[0, 0]
        return alpha.clip(0, 1)

    def _probabilities(self, small, gray):
        cv, np = self.cv, self.np
        result = self.segmenter.segment(self._image(small))
        probs = np.stack([m.numpy_view().reshape(gray.shape) for m in result.confidence_masks], axis=2)
        if probs.shape != (*gray.shape, 6) or not np.isfinite(probs).all():
            raise ValueError("Invalid Selfie Multiclass output")
        if self.prev_small is None:
            return probs
        # Both flows are estimated from plate luma, never from a generated mask.
        dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
        back = dis.calc(gray, self.prev_small, None)
        fwd = dis.calc(self.prev_small, gray, None)
        grid = np.indices(gray.shape, np.float32)[::-1].transpose(1, 2, 0)
        mapping = grid + back

        def warp(a):
            return cv.remap(a, mapping, None, cv.INTER_LINEAR)

        cycle = np.sum((back + warp(fwd)) ** 2, axis=2)
        residual = gray.astype(np.float32) - warp(self.prev_small)
        prior = warp(self.prev_probs)
        delta = np.sum((prior - probs) ** 2, axis=2)
        inside = ((mapping >= 0) & (mapping < gray.shape[0] - 1)).all(axis=2)
        support = np.exp(-cycle / 4 - (residual / 22) ** 2) * inside
        self.qc["flow_support"] = float(support.mean())
        if self.qc["flow_support"] < .30:
            self.qc["flags"].append("weak_flow")
        # No propagation at disocclusions, scene changes or incompatible classes.
        weight = .62 * support * np.exp(-delta / .40)
        return probs + weight[:, :, None] * (prior - probs)

    def _regions(self, rgb, gray, probs):
        cv, np = self.cv, self.np
        h, w = gray.shape
        # Fit local slopes at network resolution. Reconstruct from the actual
        # full-size guide so a matte can follow detail within a coarse boundary.
        guide = gray.astype(np.float32) / 255
        low = cv.resize(guide, probs.shape[:2][::-1], interpolation=cv.INTER_AREA)

        def mean(a):
            return cv.boxFilter(a, -1, (7, 7))

        center = mean(low)
        variance = mean(low * low) - center * center + .002

        def guided(p):
            mu = mean(p)
            a = (mean(low * p) - center * mu) / variance
            b = mu - a * center
            result = cv.resize(mean(a), (w, h)) * guide + cv.resize(mean(b), (w, h))
            return result.clip(0, 1)

        semantic = guided(1 - probs[:, :, 0])
        if self.rvm is None:
            self.qc["flags"].append("semantic_only")
            person = semantic
        else:
            alpha = self._matte(rgb)
            self.qc["model_disagreement"] = float(np.abs(semantic - alpha).mean())
            if self.qc["model_disagreement"] > .12:
                self.qc["flags"].append("model_disagreement")
            # Keep RVM's fine edge. Recover only high-confidence interiors that
            # both models support. Never turn a near-zero wisp into solid hair.
            core = ((semantic - .90) * 10).clip(0, 1) * ((alpha - .45) * 2).clip(0, 1)
            person = alpha + core * (1 - alpha)
        masks = {"person": person, "background": 1 - person}
        parts = ("hair", "body_skin", "face", "clothing", "accessories")
        # RVM can see much further than the semantic head, especially around
        # curls. Extend confident interiors only into that unsupported band.
        foreground = probs[:, :, 1:]
        core = cv.erode((foreground.max(axis=2) > .72).astype(np.uint8),
                        np.ones((3, 3), np.uint8)) > 0
        if core.any():
            dist, labels = cv.distanceTransformWithLabels(
                np.uint8(~core), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL)
            classes = np.zeros(int(labels.max()) + 1, np.uint8)
            classes[labels[core]] = foreground[core].argmax(axis=1) + 1
            nearest = classes[labels]
            weight = np.clip((probs[:, :, 0] - .36) * 1.6, 0, 1)
            weight *= np.clip((55 - dist) / 18, 0, 1)
        total = np.zeros_like(guide)
        for i, name in enumerate(parts, 1):
            p = probs[:, :, i]
            spread = cv.GaussianBlur(p, (0, 0), 5)
            spread *= .12
            if core.any():
                spread += weight * cv.GaussianBlur((nearest == i).astype(np.float32), (0, 0), 4)
            masks[name] = guided(p) + cv.resize(spread, (w, h))
            total += masks[name]
        # Unknown foreground belongs in the residual 'others' control.
        unknown = total < 1e-5
        masks["accessories"][unknown] = 1
        total[unknown] = 1
        gain = person / total
        for name in parts:
            masks[name] *= gain
            np.minimum(masks[name], person, out=masks[name])
        return masks

    def _follow(self, gray, xy, previous):
        """Blend the landmark residual only where forward and backward LK agree."""
        cv, np = self.cv, self.np
        size = np.linalg.norm(previous[33] - previous[133])
        win = int(np.clip(size * .25, 9, 33)) | 1
        args = dict(winSize=(win, win), maxLevel=2, flags=cv.OPTFLOW_USE_INITIAL_FLOW,
                    criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 20, .01))
        flow, ok, error = cv.calcOpticalFlowPyrLK(self.prev_gray, gray, previous, xy.copy(), **args)
        back, valid, _ = cv.calcOpticalFlowPyrLK(gray, self.prev_gray, flow, previous.copy(), **args)
        cycle = np.linalg.norm(back - previous, axis=1)
        delta = np.linalg.norm(flow - xy, axis=1)
        weight = .78 * np.exp(-(cycle / 1.5)**2 - (delta / (win * .33))**2)
        weight *= ((ok * valid).ravel() > 0) & (error.ravel() < 18)
        return xy + np.nan_to_num((flow - xy) * weight[:, None], nan=0., posinf=0., neginf=0.)

    def _contour(self, plane, points, amount=1.):
        """Antialias at 4x on a bounded feature crop, including subpixel motion."""
        cv, np = self.cv, self.np
        if amount <= 0:
            return
        x, y = np.maximum(0, np.floor(points.min(axis=0)).astype(int) - 2)
        right, bottom = np.minimum(plane.shape[::-1], np.ceil(points.max(axis=0)).astype(int) + 3)
        if right <= x or bottom <= y:
            return
        shape = (int(right - x), int(bottom - y))
        scale = 4 if max(shape) < 1024 else 2
        mask = np.zeros((shape[1] * scale, shape[0] * scale), np.uint8)
        polygon = np.rint(((points - [x, y]) + .5) * scale - .5).astype(np.int32)
        cv.fillPoly(mask, [polygon], 255)
        values = cv.resize(mask, shape, interpolation=cv.INTER_AREA).astype(np.float32)
        values = cv.GaussianBlur(values, (3, 3), .6)
        region = plane[y:bottom, x:right]
        # Float convolution can overshoot opaque by one ULP.
        np.maximum(region, (values * (amount / 255)).clip(0, 1), out=region)

    def _observations(self, rgb):
        # Different detector crops can shift the fitted lid and lip contours by
        # several pixels. Reproject two small rotations and reject outliers.
        cv, np = self.cv, self.np
        h, w = rgb.shape[:2]
        observations = []
        for angle in (0, -3, 3):
            s = min(1., 1024 / max(w, h)) if angle else 1.
            ww, hh = max(1, round(w * s)), max(1, round(h * s))
            matrix = cv.getRotationMatrix2D(((w-1)/2, (h-1)/2), angle, s)
            matrix[:, 2] += ((ww-w)/2, (hh-h)/2)
            image = cv.warpAffine(rgb, matrix, (ww, hh)) if angle else rgb
            result = self.detector.detect(self._image(image))
            unmatched = set(range(len(observations)))
            for i, face in enumerate(result.face_landmarks):
                xy = np.float32([(p.x * ww - .5, p.y * hh - .5) for p in face])
                if len(xy) != 478 or not np.isfinite(xy).all():
                    raise ValueError("Expected 478 finite face landmarks")
                if not angle:
                    scores = {s.category_name: s.score for s in result.face_blendshapes[i]}
                    observations.append(([xy], scores))
                elif unmatched:
                    xy = cv.transform(xy[None], cv.invertAffineTransform(matrix))[0]
                    distance, j = min((np.linalg.norm(observations[k][0][0][1] - xy[1]), k)
                                      for k in unmatched)
                    if distance < .15 * np.linalg.norm(xy[234] - xy[454]):
                        observations[j][0].append(xy)
                        unmatched.remove(j)
            if not observations:
                break
        for samples, scores in observations:
            median = np.median(samples, axis=0)
            radius = max(1., .01 * np.linalg.norm(median[234] - median[454]))
            weight = np.minimum(1, radius / (.001 + np.linalg.norm(samples - median, axis=2)))
            average = (samples * weight[:, :, None]).sum(axis=0) / weight.sum(axis=0)[:, None]
            yield np.float32(average), scores

    def _features(self, masks, rgb, gray):
        cv, np = self.cv, self.np
        observations = list(self._observations(rgb))
        flags = self.qc["flags"]
        count = self.qc["faces"] = len(observations)
        if not count:
            flags.append("no_face")
        if count > 1:
            flags.append("multiple_faces")
        if self.prev_frame is not None and count != len(self.prev_faces):
            flags.append("face_count_changed")
        for name in ("lips", "mouth", "eyes", "irises", "brows"):
            masks[name] = np.zeros_like(masks["face"])
        supported = np.zeros_like(masks["face"])
        old = list(self.prev_faces)
        self.prev_faces = []
        for observed, scores in observations:
            xy = observed
            width = float(np.linalg.norm(xy[234] - xy[454]))
            if width < 90 and "small_face" not in flags:
                flags.append("small_face")
            # Match observations by proximity, once per face. Never extrapolate
            # through a missed detection or use an absent face's features.
            if old:
                d = np.array([np.linalg.norm(prev[1] - xy[1]) for prev in old])
                if d.min() < .32 * width:
                    xy = self._follow(gray, xy, old.pop(int(d.argmin())))
                    self.qc["tracked_faces"] += 1
            self.prev_faces.append(xy)
            if width < 40:
                continue
            hull = cv.convexHull(xy[:468]).reshape(-1, 2)
            center = hull.mean(axis=0)
            self._contour(supported, (hull - center) * 1.30 + center)
            for side, lids, iris, brow in (
                ("Right", [33,246,161,160,159,158,157,173,133,155,154,153,145,144,163,7],
                 468, [70,63,105,66,107,55,65,52,53,46]),
                ("Left", [362,398,384,385,386,387,388,466,263,249,390,373,374,380,381,382],
                 473, [336,296,334,293,300,276,283,282,295,285]),
            ):
                lid = xy[lids]
                self._contour(masks["brows"], xy[brow])
                # Gate with the current observation, before tracking. A fast
                # blink can close the eye before the flow-aligned fit catches up.
                a, b, c, d = observed[lids[::4]]
                aspect = np.linalg.norm(b - d) / max(1, np.linalg.norm(a - c))
                blink = scores.get("eyeBlink" + side, 0)
                open_eye = min((aspect - .055) / .085, (.82 - blink) / .22,
                               (aspect - .13 + .22 * (.5 - blink)) / .075)
                if open_eye <= 0:
                    self.qc["blinks"] += 1
                    continue
                self._contour(masks["eyes"], lid, min(1., open_eye))
                # Iris radius from the four rim points. Clip to visible lids below.
                radius = np.linalg.norm(xy[iris + 1:iris + 5] - xy[iris], axis=1).mean()
                theta = np.arange(32) * (np.pi / 16)
                disk = xy[iris] + radius * np.stack([np.cos(theta), np.sin(theta)], axis=1)
                self._contour(masks["irises"], disk)
            self._contour(masks["lips"], xy[[61,185,40,39,37,0,267,269,270,409,
                                              291,375,321,405,314,17,84,181,91,146]])
            opening = np.linalg.norm(xy[13] - xy[14]) / max(1, np.linalg.norm(xy[61] - xy[291]))
            # A soft seam between closed lips can still fit as an aperture.
            jaw = max((scores.get("jawOpen", 1) - .015) / .10, (opening - .14) / .1)
            self._contour(masks["mouth"], xy[[78,191,80,81,82,13,312,311,310,415,
                                               308,324,318,402,317,14,87,178,88,95]],
                          float(np.clip(min((opening - .035) / .065, jaw), 0, 1)))

        # Partition visible facial detail. Never brighten an iris through a blink
        # or grade teeth together with lips. Unobserved faces have no skin pass.
        remaining = masks["face"] * supported
        masks["mouth"] = np.minimum(masks["mouth"], masks["lips"])
        masks["lips"] -= masks["mouth"]
        for name in ("eyes", "mouth", "lips", "brows"):
            masks[name] *= masks["face"]
            np.minimum(masks[name], remaining, out=masks[name])
            remaining -= masks[name]
        masks["face_skin"] = remaining
        masks["irises"] *= masks["eyes"]
        masks["eye_whites"] = masks["eyes"] - masks["irises"]

    def process(self, rgb, frame):
        """Process one uint8 display RGB image, returning linear float32 masks."""
        np, cv = self.np, self.cv
        if (not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3
                or rgb.dtype != np.uint8 or min(rgb.shape[:2]) < 8 or type(frame) is not int):
            raise ValueError("Expected uint8 RGB of at least 8x8 and an integer frame")
        if self.segmenter is None:
            raise ValueError("This Beauty engine has been closed")
        gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        small = cv.resize(rgb, (384, 384), interpolation=cv.INTER_AREA)
        low = cv.cvtColor(small, cv.COLOR_RGB2GRAY)
        flags = []
        if self.prev_frame is not None:
            if frame != self.prev_frame + 1 or gray.shape != self.prev_gray.shape:
                self.reset()
            elif float(cv.absdiff(low, self.prev_small).mean()) > 52:
                self.reset()
                flags.append("cut_candidate")
        self.qc = dict(frame=frame, flags=flags, faces=0, tracked_faces=0, blinks=0,
                       flow_support=0., reset=self.prev_frame is None, rvm=self.rvm is not None,
                       model_disagreement=0., uncertain_fraction=0., person_fraction=0., area_change=0.)
        try:
            probs = self._probabilities(small, low)
            masks = self._regions(rgb, gray, probs)
            if self.detector is not None:
                self._features(masks, rgb, gray)
            skin = masks.get("face_skin", masks["face"]) + masks["body_skin"]
            masks["skin"] = np.minimum(skin, masks["person"])
            fraction = float(masks["person"].mean())
            self.qc["person_fraction"] = fraction
            uncertainty = float((probs.max(axis=2) < .6).mean())
            self.qc["uncertain_fraction"] = uncertainty
            if fraction < .005:
                flags.append("no_person")
            if uncertainty > .20:
                flags.append("uncertain_edges")
            if self.prev_fraction is not None:
                self.qc["area_change"] = abs(fraction - self.prev_fraction)
                if self.qc["area_change"] > .12:
                    flags.append("area_jump")
            self.prev_fraction = fraction
            self.prev_gray, self.prev_small, self.prev_probs = gray, low, probs
            self.prev_frame = frame
            return {name: masks[name] for name in self.channels}
        except Exception:
            self.reset()
            raise
