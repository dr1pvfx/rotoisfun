#!/usr/bin/env python3
"""Fit Google GNM v4 Head to one local shot. See docs/gnm.md for setup."""

import argparse
from contextlib import closing
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np


def skin_topology(head):
    """Keep skin UDIM 1001. Position sharing and texture seams are independent."""
    mask = np.asarray(head.triangle_udim_tiles) == 1001
    faces = np.asarray(head.triangles)[mask]
    corners = np.asarray(head.triangle_uvs_udim)[mask]
    if not len(faces) or corners.shape != (*faces.shape, 2):
        raise ValueError("Missing GNM skin triangles or UVs")
    if not np.isfinite(corners).all() or corners.min() < 0 or corners.max() > 1:
        raise ValueError("Invalid skin UVs")
    if faces.min() < 0 or faces.max() >= head.num_vertices:
        raise ValueError("Invalid position indices")
    indices, tri = np.unique(faces.ravel(), return_inverse=True)
    uv, uv_tri = np.unique(corners.reshape(-1, 2), axis=0, return_inverse=True)
    return indices, {
        "triangles": tri.reshape(-1, 3).tolist(),
        "uv": uv.tolist(),
        "uv_triangles": uv_tri.reshape(-1, 3).tolist(),
    }


def camera_frame(number, xyz, world_to_camera, intrinsics):
    """Apply the fitted world-to-camera transform once. Keep perspective."""
    k = intrinsics
    if not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError(f"Bad intrinsics at frame {number}")
    if not np.allclose([k[0, 1], k[1, 0], *k[2]], [0, 0, 0, 0, 1]):
        raise ValueError(f"Unsupported camera at frame {number}")
    vertices = xyz @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    if not np.isfinite(vertices).all() or np.any(vertices[:, 2] <= 0):
        raise ValueError(f"Bad 3D solve at frame {number}")
    return {
        "frame": number,
        "camera": dict(
            projection="perspective",
            fx=float(k[0, 0]),
            fy=float(k[1, 1]),
            cx=float(k[0, 2]),
            cy=float(k[1, 2]),
        ),
        "vertices": vertices.tolist(),
    }


def check_track(observations, first, count):
    valid = np.asarray(observations.boxes.mask, dtype=bool).reshape(count)
    if observations.mask is not None:
        valid = valid & np.broadcast_to(np.asarray(observations.mask), (1, count, 1)).reshape(count)
    weights = np.asarray(observations.landmarks.weights).reshape(count, -1)
    good = valid & (np.sum(np.isfinite(weights) & (weights > 0), axis=1) >= 4)
    if not good.all():
        bad = first + int(np.flatnonzero(~good)[0])
        raise ValueError(f"Missing facial track at frame {bad}. Split the shot at the gap.")


def reprojection_errors(predicted, observations, first, max_error):
    """Median error for each view of this track, excluding zero-weight points."""
    distances = np.linalg.norm(np.asarray(predicted) - np.asarray(observations.points), axis=-1)
    valid = np.asarray(observations.weights) > 0
    result = []
    for i, (d, mask) in enumerate(zip(distances[0, :, 0], valid[0, :, 0])):
        error = float(np.median(d[mask])) if mask.any() else math.inf
        if not math.isfinite(error) or (max_error is not None and error > max_error):
            raise ValueError(f"Rejected landmark fit at frame {first+i} ({error:.3f} px median)")
        result.append(error)
    return result


def read_plate(args):
    # Share the local-only reader with the lightweight face solver. No
    # MediaPipe import is needed to read the plate.
    from face_mesh import MOVIES, movie, sequence

    source = (
        movie(args)
        if args.input.suffix.lower() in MOVIES
        else sequence(args.input, args.first, args.last)
    )
    with closing(source):
        frames = list(source)
    if not frames or (args.last is not None and len(frames) != args.last - args.first + 1):
        raise ValueError("The requested range exceeds the decoded plate")
    if any(im.shape != frames[0].shape for im in frames):
        raise ValueError("Changing input dimensions")
    return frames


def fit(args):
    # GNM's public processors, in the order used by its video example. Keep
    # all model loading local. Never run the remote checkpoint factories.
    from gnm.prediction import gnm_loader
    from gnm.prediction.fitter import collection, first_order_fitter, forward, parameters, pending
    from gnm.prediction.fitter.losses import face_losses
    from gnm.prediction.fitter.processors import (
        box,
        gmr,
        image_io,
        intrinsics,
        landmark_weights,
        landmarks,
        pipeline,
        pnp_initializer,
    )
    from gnm.prediction.fitter.scenarios import collection_builder, presets, scenario
    from gnm.prediction.predictors import gmr as gmr_predictor, landmarks as glr
    from gnm.prediction.predictors.detectors import sliding_window_detector
    from gnm.prediction.predictors.trackers import landmark_tracker
    from gnm.shape import gnm_jax, gnm_numpy

    frames = read_plate(args)
    height, width = frames[0].shape[:2]
    count = len(frames)

    head = gnm_numpy.GNM.from_custom_file(args.models / "head" / "gnm_head.npz")
    if (
        head.major_version != gnm_numpy.GNMMajorVersion.V4
        or head.variant != gnm_numpy.GNMVariant.HEAD
    ):
        raise ValueError("Expected GNM v4 Head")
    gnm_loader.register_fitter_vertex_groups(head)
    shape = gnm_jax.GNM.from_gnm(head)
    detector_model = glr.LandmarkModel.from_custom_dir(args.models / "glr")
    tracker = landmark_tracker.LandmarkTracker(
        model=detector_model,
        detector=sliding_window_detector.SlidingWindowDetector(model=detector_model),
    )
    builder = collection_builder.CollectionBuilder.from_scenario(
        scenario.Scenario.SINGLE_PERSON_VIDEO,
        image_processor=image_io.ImageProcessor.from_images(frames),
        gnm_np=head,
    )
    detect = pipeline.ProcessorPipeline(
        processors=(
            builder.processors[0],
            box.DetectorTrackerBoxProcessor(tracker=tracker),
            landmarks.DenseLandmarksProcessor(model=detector_model, refinement_steps=1),
            *builder.processors[1:],
            landmark_weights.OutOfFrameWeightsProcessor(),
            intrinsics.IntrinsicsFromImageSizeProcessor(),
        )
    )
    obs, params = detect.process(collection.Collection(), parameters.FittingParameters())
    check_track(obs, args.first, count)
    del frames, builder, detect, tracker, detector_model
    if args.with_gmr:
        regressor = gmr_predictor.GMRModel.from_custom_dir(
            args.models / "gmr", signature="inference_with_camera_to_image"
        )
        obs, params = gmr.GMRProcessor(model=regressor, gnm_np=head).process(obs, params)
        del regressor
    # Fitting uses landmark observations and the seeded camera. Keep RGB
    # batches out of the optimizer and release their backing storage.
    obs = obs.replace(image=pending.PENDING)
    obs, params = pnp_initializer.GNMPnPInitializer(gnm_np=head).process(obs, params)

    def evaluate(parameters, collection):
        return forward.landmark_fitting_forward(
            gnm_jnp=shape, parameters=parameters, collection=collection
        )

    stages = []
    for stage in presets.video_preset():
        changes = dict(
            num_steps=args.steps, learning_rate=presets.warmup_cosine_schedule(args.steps)
        )
        if stage.name == "temporal_fitting":
            changes["sampler"] = replace(stage.sampler, steps_per_chunk=args.steps)
        stages.append(replace(stage, **changes))
    fitter = first_order_fitter.FirstOrderFitter(
        stages=tuple(stages),
        forward_fn=evaluate,
        losses=face_losses.build_face_loss(gnm_np=head),
    )
    obs, params = fitter.process(obs, params)
    result = evaluate(params, obs)
    world_to_camera, k = result.camera.get_opencv_matrices()
    transforms = np.broadcast_to(np.asarray(world_to_camera), (1, count, 1, 4, 4))[0, :, 0]
    lenses = np.broadcast_to(np.asarray(k), (1, count, 1, 3, 3))[0, :, 0]
    posed = np.asarray(result.gnm_output.vertices)[0, :, 0]
    indices, topology = skin_topology(head)
    residuals = reprojection_errors(result.landmarks_2d, obs.landmarks, args.first, args.max_error)
    header = dict(
        version=1,
        provider="google-gnm",
        width=width,
        height=height,
        **topology,
        metadata=dict(
            model="GNM v4 Head",
            udim=1001,
            units="metres",
            fps=args.fps,
            with_gmr=args.with_gmr,
            steps_per_stage=args.steps,
            median_reprojection_px=residuals,
        ),
    )
    return header, (
        camera_frame(args.first + i, posed[i, indices], transforms[i], lenses[i])
        for i in range(count)
    )


def publish(output, header, frames):
    """Stream frames to a temporary sibling and never overwrite another run."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp) / "mesh.json"
        with path.open("w", encoding="utf-8") as file:
            file.write(json.dumps(header, allow_nan=False, separators=(",", ":"))[:-1])
            file.write(',"frames":[')
            count = 0
            for count, item in enumerate(frames, 1):
                if count > 1:
                    file.write(",")
                file.write(json.dumps(item, allow_nan=False, separators=(",", ":")))
            if count == 0:
                raise ValueError("Empty GNM solve")
            file.write("]}\n")
        os.link(path, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="Local single-person video or image sequence"
    )
    parser.add_argument("--output", type=Path, required=True, help="New surface JSON")
    parser.add_argument("--first", type=int, default=1001)
    parser.add_argument("--last", type=int)
    parser.add_argument(
        "--fps", type=float, default=25.0, help="Shot frame rate metadata (default 25)"
    )
    parser.add_argument("--models", type=Path, default=os.environ.get("ROTOISFUN_GNM_MODELS"))
    parser.add_argument(
        "--steps", type=int, default=2000, help="Per stage. Lower values for previews."
    )
    parser.add_argument(
        "--with-gmr", action="store_true", help="Warm-start with local GMR before PnP"
    )
    parser.add_argument(
        "--max-error", type=float, help="Reject frames above this median reprojection error in px"
    )
    args = parser.parse_args()
    args.input = args.input.absolute()
    args.output = args.output.absolute()
    if args.output.exists() or args.output.is_symlink():
        parser.error("Choose a new --output path")
    if root := os.environ.get("ROTOISFUN_ROOT"):
        allowed = Path(root).resolve(strict=True)
        if not args.input.resolve().is_relative_to(
            allowed
        ) or not args.output.resolve().is_relative_to(allowed):
            parser.error("Input or output is outside the configured shot root")
    if args.last is not None and args.last < args.first:
        parser.error("Reversed range")
    if args.steps < 1 or not math.isfinite(args.fps) or args.fps <= 0:
        parser.error("Use positive --steps and --fps")
    if args.max_error is not None and not (0 < args.max_error < math.inf):
        parser.error("Use a positive finite --max-error")
    if args.models is None:
        parser.error("Set --models or ROTOISFUN_GNM_MODELS to a local model directory")
    required = ["head/gnm_head.npz", "glr/metadata.json", "glr/model.tflite"]
    if args.with_gmr:
        required.extend(["gmr/metadata.json", "gmr/model.tflite"])
    for filename in required:
        if not (args.models / filename).is_file():
            parser.error(f"Missing {filename} under --models. Follow docs/gnm.md.")
    publish(args.output, *fit(args))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ImportError) as error:
        sys.exit(f"GNM fit failed: {error}")
