#!/usr/bin/env python3
"""Segment all or selected text matches with a local SAM 3 checkpoint."""

from _roto_sam import checkpoint, main


def object_ids(outputs):
    import numpy as np

    ids = np.asarray(outputs["out_obj_ids"])
    if (ids.shape != (len(outputs["out_binary_masks"]),) or ids.dtype.kind not in "iu"
            or len(np.unique(ids)) != len(ids)):
        raise ValueError("SAM 3 returned invalid object IDs")
    return ids


def select_ids(outputs, indices):
    import numpy as np

    ids = object_ids(outputs)
    if max(indices) >= len(ids):
        raise ValueError(f"SAM 3 found only {len(ids)} reference instances. Review indices.")
    boxes = np.asarray(outputs["out_boxes_xywh"])
    if boxes.shape != (len(ids), 4) or not np.isfinite(boxes).all():
        raise ValueError("SAM 3 returned invalid reference boxes")
    # Rank by horizontal center only once. Use object ID to resolve exact ties.
    order = np.lexsort((ids, boxes[:, 0] + boxes[:, 2] * 0.5))
    return ids[order[indices]]


def filter_masks(outputs, selected, threshold):
    import numpy as np

    masks = outputs["out_binary_masks"]
    if selected is None and threshold is None:
        return masks
    keep = np.ones(len(masks), dtype=bool)
    if selected is not None:
        keep &= np.isin(object_ids(outputs), selected)
    if threshold is not None:
        scores = np.asarray(outputs["out_probs"])
        if (scores.shape != keep.shape or not np.isfinite(scores).all()
                or np.any((scores < 0) | (scores > 1))):
            raise ValueError("SAM 3 returned invalid object scores")
        keep &= scores >= threshold
    return masks[keep]


def prepare(project, options):
    if (not isinstance(options, dict) or set(options) - {"text", "frame", "indices", "score_threshold"}
            or not isinstance(options.get("text"), str) or not options["text"].strip()):
        raise ValueError("Expected non-empty text with optional frame, indices and score_threshold")
    frame = options.get("frame", project["first"])
    if type(frame) is not int or not project["first"] <= frame <= project["last"]:
        raise ValueError("SAM 3 frame must be a project frame number")
    start = frame - project["first"]
    indices = options.get("indices")
    if "indices" in options and (not isinstance(indices, list) or not indices
            or any(type(i) is not int or i < 0 for i in indices) or len(set(indices)) != len(indices)):
        raise ValueError("Expected indices to be a nonempty list of distinct nonnegative integers")
    threshold = options.get("score_threshold")
    if "score_threshold" in options and (type(threshold) not in (int, float) or not 0 <= threshold <= 1):
        raise ValueError("Expected score_threshold in [0, 1]")
    weights = checkpoint("ROTOISFUN_SAM3_CHECKPOINT")

    import torch
    from sam3.model_builder import build_sam3_video_predictor

    if not torch.cuda.is_available():
        raise RuntimeError("The upstream SAM 3 predictor requires a CUDA GPU")

    def predict(frames):
        predictor = build_sam3_video_predictor(checkpoint_path=weights, gpus_to_use=[0])
        try:
            session = predictor.handle_request({
                "type": "start_session", "resource_path": str(frames),
            })["session_id"]
            try:
                prompt = predictor.handle_request({
                    "type": "add_prompt", "session_id": session,
                    "frame_index": start, "text": options["text"].strip(),
                })
                selected = select_ids(prompt["outputs"], indices) if indices else None
                direction = "both" if start else "forward"
                if start and frame == project["last"]:
                    # Meta treats a first pass from a boundary as complete. A forward
                    # pass here would make the reverse pass fetch an empty cache.
                    yield start, filter_masks(prompt["outputs"], selected, threshold)
                    direction = "backward"
                del prompt
                for item in predictor.handle_stream_request({
                    "type": "propagate_in_video", "session_id": session,
                    "propagation_direction": direction, "start_frame_index": start,
                }):
                    yield item["frame_index"], filter_masks(item["outputs"], selected, threshold)
            finally:
                predictor.handle_request({"type": "close_session", "session_id": session})
        finally:
            predictor.shutdown()

    return predict


if __name__ == "__main__":
    main(prepare)
