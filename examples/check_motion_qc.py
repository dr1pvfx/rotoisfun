"""Independently compare two PNG16 master sequences using OpenCV DIS flow.

The first decoded plate frame must correspond to --first. Coverage can change
for valid reasons. This estimates consistency, and needs visual review.
"""

import argparse
import json
from pathlib import Path
from statistics import mean

import cv2 as cv
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plate", type=Path)
    parser.add_argument("before", type=Path, help="directory with matte.####.png")
    parser.add_argument("after", type=Path, help="directory with matte.####.png")
    parser.add_argument("--first", type=int, default=1001)
    parser.add_argument("--last", type=int, required=True)
    parser.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "W", "H"), required=True)
    args = parser.parse_args()
    if args.last - args.first < 2:
        parser.error("Choose at least three frames")
    cv.setNumThreads(3)
    video = cv.VideoCapture(str(args.plate))
    crossings = []

    def frame(number):
        ok, rgb = video.read()
        if not ok:
            raise OSError(f"Cannot decode plate frame {number}")
        y = cv.cvtColor(rgb, cv.COLOR_BGR2GRAY)
        a, b = [
            cv.imread(str(d / f"matte.{number:04}.png"), cv.IMREAD_UNCHANGED)
            for d in (args.before, args.after)
        ]
        for mat in (a, b):
            if mat is None or mat.dtype != np.uint16 or mat.shape != y.shape:
                raise ValueError(f"Expected plate-sized grayscale PNG16 at frame {number}")
        if number in (args.first, args.last) and not np.array_equal(a, b):
            raise ValueError(f"Changed endpoint at frame {number}")
        crossings.append(int(np.count_nonzero((a >= 32768) != (b >= 32768))))
        small = cv.resize(y, None, fx=1/3, fy=1/3, interpolation=cv.INTER_AREA)
        return y, np.dstack((a, b)), small

    prev, here = frame(args.first), frame(args.first + 1)
    h, w = here[0].shape
    x, y, width, height = args.crop
    if min(x, y) < 0 or min(width, height) < 1 or x + width > w or y + height > h:
        parser.error("The crop must fit the plate")
    roi = np.s_[y:y+height, x:x+width]
    grid = np.mgrid[:h, :w].astype("f")[::-1].transpose(1, 2, 0).copy()
    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
    dis.setFinestScale(0)

    def match(src, dst):
        flow = cv.resize(dis.calc(src[2], dst[2], None), (w, h)) * 3.0 + grid

        def warp(image):
            return cv.remap(image, flow, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)

        err = cv.absdiff(src[0], warp(dst[0])).astype("f")
        weight = (1 - np.clip((err - 5) / 15, 0, 1)) * (
            1 - np.clip((cv.blur(err, (5, 5)) - 4) / 9, 0, 1)
        )
        return warp(dst[1]), weight

    stats = []
    for number in range(args.first + 1, args.last):
        nxt = frame(number + 1)
        left, u = match(here, prev)
        right, v = match(here, nxt)
        weight = u * v
        center = here[1]
        row = {
            "frame": number,
            "half_contour_changes": crossings[-2],
            "changed": int((center[:, :, 0] != center[:, :, 1]).sum()),
        }
        for i, label in enumerate(("before", "after")):
            prediction = (left[:, :, i].astype("f") + right[:, :, i].astype("f")) * 0.5
            err = abs(center[:, :, i].astype("f") - prediction) / 65535
            support = float(np.sum(weight[roi]))
            row[label + "_roi_mae"] = float(np.sum((weight * err)[roi]) / support) if support else None
            high = (err > 0.20) & (weight > 0.8)
            row[label + "_high"] = int(high.sum())
            row[label + "_roi_high"] = int(high[roi].sum())
        stats.append(row)
        prev, here = here, nxt
    video.release()
    summary = {
        "checked_frames": len(crossings),
        "pixels": w * h * len(crossings),
        "half_contour_changes": sum(crossings),
        "roi": args.crop,
        **{k: sum(row[k] for row in stats) for k in ("before_high", "after_high", "changed")},
    }
    for key in ("before", "after"):
        errors = [row[key + "_roi_mae"] for row in stats if row[key + "_roi_mae"] is not None]
        summary["mean_roi_" + key] = mean(errors) if errors else None
    print(json.dumps({"summary": summary, "windows": stats}, indent=2))


if __name__ == "__main__":
    main()
