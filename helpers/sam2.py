#!/usr/bin/env python3
"""Track a full-resolution first-frame box with a local SAM 2.1 checkpoint."""

import os

from _roto_sam import checkpoint, main


def prepare(project, options):
    if not isinstance(options, dict) or set(options) != {"box"}:
        raise ValueError("Expected one box option, [x0, y0, x1, y1]")
    box = options["box"]
    if (not isinstance(box, list) or len(box) != 4
            or not all(type(v) in (float, int) for v in box)
            or not 0 <= box[0] < box[2] <= project["width"]
            or not 0 <= box[1] < box[3] <= project["height"]):
        raise ValueError("Box must have positive area and lie within the plate")
    weights = checkpoint("ROTOISFUN_SAM2_CHECKPOINT")
    config = os.getenv("ROTOISFUN_SAM2_CONFIG", "configs/sam2.1/sam2.1_hiera_l.yaml")

    import torch
    from sam2.build_sam import build_sam2_video_predictor

    device = os.getenv("ROTOISFUN_SAM2_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

    def predict(frames):
        with torch.inference_mode():
            predictor = build_sam2_video_predictor(config, weights, device=device)
            state = predictor.init_state(video_path=str(frames))
            predictor.add_new_points_or_box(
                inference_state=state, frame_idx=0, obj_id=1, box=box
            )
            for index, _, logits in predictor.propagate_in_video(state, start_frame_idx=0):
                yield index, logits > 0

    return predict


if __name__ == "__main__":
    main(prepare)
