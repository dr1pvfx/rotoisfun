#!/usr/bin/env python3
"""Segment all instances matching one text prompt with a local SAM 3 checkpoint."""

from _roto_sam import checkpoint, main


def prepare(project, options):
    if (not isinstance(options, dict) or set(options) != {"text"}
            or not isinstance(options["text"], str) or not options["text"].strip()):
        raise ValueError("Expected one non-empty text option")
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
                predictor.handle_request({
                    "type": "add_prompt", "session_id": session,
                    "frame_index": 0, "text": options["text"].strip(),
                })
                for item in predictor.handle_stream_request({
                    "type": "propagate_in_video", "session_id": session,
                    "propagation_direction": "forward", "start_frame_index": 0,
                }):
                    yield item["frame_index"], item["outputs"]["out_binary_masks"]
            finally:
                predictor.handle_request({"type": "close_session", "session_id": session})
        finally:
            predictor.shutdown()

    return predict


if __name__ == "__main__":
    main(prepare)
