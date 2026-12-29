"""Calibrated floor recognition, independent of ROS and the camera."""

import io

import cv2
import numpy as np
import yaml


def read_config(path):
    with io.open(path, encoding="utf-8") as stream:
        return validate_config(yaml.safe_load(stream))


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError("Expected a YAML mapping")
    try:
        left, top, right, bottom = config["roi"]
        rows = config["floor_rows"]
        valid_geometry = (
            0 <= left < right <= 1 and 0 <= top < bottom <= 1 and len(rows) > 0
            and all(top < row < bottom for row in rows)
            and all(lower > upper for lower, upper in zip(rows, rows[1:]))
        )
        valid_thresholds = (np.isfinite(config["rise_c"]) and config["rise_c"] > 0
                            and np.isfinite(config["rise_relative"]) and config["rise_relative"] > 0
                            and int(config["min_pixels"]) == config["min_pixels"] and config["min_pixels"] >= 1
                            and 0 <= config["peak_share"] <= 1)
        valid_flags = (isinstance(config["calibrated"], bool)
                       and config["rotation"] in (0, 90, 180, 270))
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError("Invalid thermal config: %s" % error)
    if not (valid_geometry and valid_thresholds and valid_flags):
        raise ValueError("Invalid thermal ROI, floor rows, thresholds or calibration settings")
    return config


def rotate(values, degrees):
    return np.rot90(values, -(degrees // 90))


def inspect(values, unit, config):
    """Inspect a matrix that is already oriented like the calibration image."""
    if unit not in ("C", "relative"):
        raise ValueError("Expected temperature unit C or relative")
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected a finite two-dimensional thermal matrix")

    height, width = values.shape
    left, top, right, bottom = [int(round(fraction * size)) for fraction, size in
                                zip(config["roi"], (width, height, width, height))]
    roi = np.ascontiguousarray(values[top:bottom, left:right])
    if min(roi.shape) < 3:
        raise ValueError("Thermal ROI must be at least 3 by 3 pixels")

    filtered = cv2.medianBlur(roi, 3)
    lower, upper = np.percentile(roi, (25, 75))
    middle = roi[(roi >= lower) & (roi <= upper)]
    background = float(middle.mean()) if middle.size else float(np.median(roi))
    min_rise = config["rise_c"] if unit == "C" else config["rise_relative"]
    threshold = background + max(min_rise, 6.0 * (upper - lower) / 1.349,
                                 config["peak_share"] * (filtered.max() - background))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(filtered >= threshold), connectivity=8)

    centers = np.asarray(config["floor_rows"]) * height
    boundaries = np.concatenate(([bottom], (centers[:-1] + centers[1:]) / 2.0, [top]))
    hotspots = []
    for floor, (end, start) in enumerate(zip(boundaries, boundaries[1:]), 1):
        first = max(0, int(np.floor(start)) - top)
        last = min(roi.shape[0], int(np.ceil(end)) - top)
        if first >= last:
            continue
        band = filtered[first:last]
        y, x = np.unravel_index(band.argmax(), band.shape)
        label = labels[first + y, x]
        if label == 0 or stats[label, cv2.CC_STAT_AREA] < config["min_pixels"]:
            continue
        yy, xx = np.nonzero(labels == label)
        row = float(np.average(yy, weights=filtered[yy, xx] - background)) + top
        if int(np.argmin(abs(centers - row))) + 1 != floor:
            continue
        x0, y0, box_width, box_height, _ = [int(value) for value in stats[label]]
        hotspots.append({"floor": floor, "row": round(row, 1), "peak": round(float(roi[yy, xx].max()), 2),
                         "box": [left + x0, top + y0, left + x0 + box_width, top + y0 + box_height]})

    hottest = max(hotspots, key=lambda spot: spot["peak"]) if hotspots else None
    return {"status": "ok", "floor": hottest["floor"] if hottest else 0,
            "floors": [spot["floor"] for spot in hotspots], "unit": unit, "hotspots": hotspots,
            "peak": hottest["peak"] if hottest else None, "background": round(background, 2)}


def preview(values, hotspots):
    low, high = float(values.min()), float(values.max())
    intensity = (values - low) / max(high - low, 0.001)
    image = cv2.applyColorMap(np.uint8(intensity * 255), cv2.COLORMAP_JET)
    for spot in hotspots:
        x0, y0, x1, y1 = spot["box"]
        cv2.rectangle(image, (x0, y0), (x1 - 1, y1 - 1), (255, 255, 255), 1)
        cv2.putText(image, str(spot["floor"]), (x0, max(y0 - 3, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return image
