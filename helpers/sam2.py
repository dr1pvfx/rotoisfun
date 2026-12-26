#!/usr/bin/env python3
"""Track an object or solve frames independently with local SAM 2.1."""

import os
from pathlib import Path
import re

from _roto_sam import checked, checkpoint, main

DEFAULT_BATCH_SIZE = 2


def seed_path(project, name, frame):
    raster = next((r for r in project.get("rasters", []) if r["id"] == name), None)
    if raster is None or raster["component"] != "luma":
        raise ValueError("mask must name an existing luma raster ID")
    if not raster["first"] <= frame <= raster["last"]:
        raise ValueError(f"Seed raster does not cover frame {frame}")
    source = Path(raster["source"])
    token = re.search(r"#+|%(\d*)d", source.name)
    if token:
        pad = len(token[0]) if token[0][0] == "#" else int(token[1] or "0")
        if pad > 12:
            raise ValueError("Invalid seed mask padding")
        source = source.with_name(
            source.name[:token.start()] + f"{frame:0{pad}d}" + source.name[token.end():]
        )
    return checked(source)


def seed_mask(project, path):
    import numpy as np
    from PIL import Image

    # Re-check the actual sequence member immediately before opening it.
    with Image.open(checked(path), formats=["PNG"]) as image:
        if (image.size != (project["width"], project["height"])
                or image.mode not in ("L", "I;16", "I")):
            raise ValueError("Expected a plate-sized grayscale PNG8 or PNG16 seed")
        return np.asarray(image) >= (128 if image.mode == "L" else 32768)


def prompt(project, item):
    if not isinstance(item, dict) or set(item) - {"frame", "box", "points", "labels", "mask"}:
        raise ValueError("Expected a box, points with labels, or a seed mask")
    if "mask" in item:
        if set(item) - {"frame", "mask"} or not isinstance(item["mask"], str):
            raise ValueError("Use a mask raster ID alone on its frame")
        return {"mask": seed_path(project, item["mask"], item.get("frame", project["first"]))}
    width, height = project["width"], project["height"]
    data = {}
    if "box" in item:
        box = item["box"]
        if (not isinstance(box, list) or len(box) != 4
                or not all(type(v) in (float, int) for v in box)
                or not 0 <= box[0] < box[2] <= width
                or not 0 <= box[1] < box[3] <= height):
            raise ValueError("Box must have positive area and lie within the plate")
        data["box"] = box
    if "points" in item or "labels" in item:
        pts, labels = item.get("points"), item.get("labels")
        if (not isinstance(pts, list) or not pts or not isinstance(labels, list)
                or len(pts) != len(labels)
                or not all(type(label) is int and label in (0, 1) for label in labels)):
            raise ValueError("Supply matching nonempty points and labels, 1 for foreground or 0 for background")
        for point in pts:
            if (not isinstance(point, list) or len(point) != 2
                    or not all(type(v) in (float, int) for v in point)
                    or not 0 <= point[0] < width or not 0 <= point[1] < height):
                raise ValueError("Points must be [x,y] pairs inside the plate")
        data.update(points=pts, labels=labels)
    if not data:
        raise ValueError("Missing SAM 2 prompt")
    return data


def prompts(project, options):
    if not isinstance(options, dict):
        raise ValueError("Expected SAM 2 options")
    manual = options.get("manual", False)
    if type(manual) is not bool:
        raise ValueError("manual must be a boolean")
    allowed = {"keyframes", "manual"}
    if manual:
        if "keyframes" not in options:
            raise ValueError("Use a keyframes array in manual mode")
        allowed.add("batch_size")
        size = options.get("batch_size", DEFAULT_BATCH_SIZE)
        if type(size) is not int or not 1 <= size <= 8:
            raise ValueError("Manual batch_size must be an integer from 1 to 8")
    single = "keyframes" not in options
    if single:
        items = [{k: v for k, v in options.items() if k != "manual"}]
    else:
        items = options["keyframes"]
        if set(options) - allowed or not isinstance(items, list) or not items:
            raise ValueError("Supply a nonempty keyframes array and valid mode options")
    keys = {}
    layout = None
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Each prompt must be an object")
        frame = item.get("frame", project["first"] if single else None)
        if type(frame) is not int or not project["first"] <= frame <= project["last"]:
            raise ValueError("Use a project frame number within the shot range")
        index = frame - project["first"]
        if index in keys:
            raise ValueError(f"Duplicate SAM 2 prompt for frame {frame}")
        if manual and "mask" in item:
            raise ValueError("Manual prompts cannot use a mask")
        keys[index] = prompt(project, item)
        if manual:
            current = ("box" in item, item.get("labels"))
            if layout is not None and current != layout:
                raise ValueError("Manual keys must keep the same box presence, point count and labels")
            layout = current
    return sorted(keys.items())


def interpolated_prompts(keys, count):
    """Stream ordered prompts, holding the first and last outside the keyed range."""
    import numpy as np

    def arrays(data):
        return {k: np.asarray(v, dtype=np.int32 if k == "labels" else np.float32)
                for k, v in data.items()}

    entries = iter(keys)
    start, data = next(entries)
    left = arrays(data)
    for _ in range(start):
        yield left
    for end, data in entries:
        right = arrays(data)
        for index in range(start, end):
            t = (index - start) / (end - start)
            yield {k: a if k == "labels" else a + t * (right[k] - a)
                   for k, a in left.items()}
        start, left = end, right
    for _ in range(start, count):
        yield left


def predict_independent(predictor, frames, keys, count, batch_size):
    import numpy as np
    from PIL import Image

    stream = interpolated_prompts(keys, count)
    for start in range(0, count, batch_size):
        images, batch = [], []
        for index in range(start, min(start + batch_size, count)):
            with Image.open(frames / f"{index:08d}.jpg") as frame:
                images.append(np.array(frame.convert("RGB")))
            batch.append(next(stream))
        predictor.set_image_batch(images)
        masks, _, _ = predictor.predict_batch(
            point_coords_batch=[p["points"] for p in batch] if "points" in batch[0] else None,
            point_labels_batch=[p["labels"] for p in batch] if "labels" in batch[0] else None,
            box_batch=[p["box"] for p in batch] if "box" in batch[0] else None,
            multimask_output=False,
        )
        if len(masks) != len(batch):
            raise ValueError("Expected one SAM 2 mask per manual input image")
        for i, mask in enumerate(masks):
            if mask.shape != (1, *images[i].shape[:2]):
                raise ValueError(f"Invalid SAM 2 manual mask shape at index {start + i}: {mask.shape}")
            yield start + i, mask > 0


def prepare(project, options):
    keys = prompts(project, options)
    weights = checkpoint("ROTOISFUN_SAM2_CHECKPOINT")
    config = os.getenv("ROTOISFUN_SAM2_CONFIG", "configs/sam2.1/sam2.1_hiera_l.yaml")

    import torch
    if options.get("manual"):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    else:
        from sam2.build_sam import build_sam2_video_predictor

    device = os.getenv("ROTOISFUN_SAM2_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

    def predict(frames):
        with torch.inference_mode():
            if options.get("manual"):
                predictor = SAM2ImagePredictor(build_sam2(config, weights, device=device))
                count = project["last"] - project["first"] + 1
                size = options.get("batch_size", DEFAULT_BATCH_SIZE)
                yield from predict_independent(predictor, frames, keys, count, size)
                return

            predictor = build_sam2_video_predictor(config, weights, device=device)
            state = predictor.init_state(video_path=str(frames))
            for index, key in keys:
                if "mask" in key:
                    predictor.add_new_mask(
                        inference_state=state, frame_idx=index, obj_id=1,
                        mask=seed_mask(project, key["mask"]),
                    )
                else:
                    predictor.add_new_points_or_box(
                        inference_state=state, frame_idx=index, obj_id=1, **key
                    )
            start = keys[0][0]
            for index, _, logits in predictor.propagate_in_video(state, start_frame_idx=start):
                yield index, logits > 0
            if start:
                # The reverse generator includes the conditioning frame again.
                for index, _, logits in predictor.propagate_in_video(
                    state, start_frame_idx=start, reverse=True
                ):
                    if index != start:
                        yield index, logits > 0

    return predict


if __name__ == "__main__":
    main(prepare)
