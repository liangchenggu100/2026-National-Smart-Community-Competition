"""Estimate the full sign from the layout of its bright characters."""
import cv2
import numpy as np


SUFFIX_POSITIONS = np.array([0, 1.45, 2.45, 3.45, 4.45, 5.45])


def row_matches(stats):
    left, top, width, height, area = stats.T
    centers_x, centers_y = left + width / 2, top + height / 2
    is_glyph = ((height >= 10) & (height <= 88) & (width >= 2)
                & (width >= .065 * height) & (width <= .88 * height)
                & (area >= .16 * width * height))
    glyphs = np.flatnonzero(is_glyph)
    for first in glyphs:
        first_height = height[first]
        dx = centers_x - centers_x[first]
        dy = centers_y - centers_y[first]
        neighbors = (is_glyph & (height >= .68 * first_height) & (height <= 1.42 * first_height)
                     & (dx > 0) & (abs(dy) <= .24 * dx + .20 * first_height))
        ends = np.flatnonzero(neighbors & (dx >= 2.35 * first_height) & (dx <= 5.15 * first_height))
        if not len(ends):
            continue
        nearby = np.flatnonzero(neighbors & (dx <= 5.65 * first_height))
        for last in ends:
            pitch = dx[last] / SUFFIX_POSITIONS[-1]
            slope = dy[last] / dx[last]
            along = dx[nearby] / pitch
            off_row = abs(dy[nearby] - slope * dx[nearby]) / first_height
            deviation = abs(along - SUFFIX_POSITIONS[1:-1, None])
            tolerance = np.where(width[nearby] < .24 * height[nearby], .49, .34)
            distance = deviation + off_row
            distance[(deviation > tolerance) | (off_row > .20)] = np.inf
            closest = distance.argmin(axis=1)
            errors = distance[np.arange(len(closest)), closest]
            if not np.isfinite(errors).all() or errors.mean() > .24:
                continue
            ordered = np.r_[first, nearby[closest], last]
            if np.any(np.diff(centers_x[ordered]) < .47 * pitch):
                continue
            yield ordered, pitch, slope, float(errors.mean())


def locate_plate_by_glyphs(image):
    """Return an estimated xyxy sign box, or None if the whole row is not visible."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = min(1., 640. / gray.shape[1])
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    frame_height, frame_width = gray.shape
    best_score, best_box = np.inf, None
    for block, contrast in ((31, 20), (41, 28)):
        mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, block, -contrast)
        mask[gray < 105] = 0
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        left, top, width, height, area = stats[1:].T
        inside = ((left > 0) & (top > 0) & (left + width < frame_width)
                  & (top + height < frame_height) & (area >= 5))
        components = stats[1:][inside]
        left, top, width, height, area = components.T
        bottom = top + height
        center_x, center_y = left + width / 2, top + height / 2
        for row, pitch, slope, error in row_matches(components):
            first, last = row[0], row[-1]
            glyph_height = float(np.median(height[row]))
            start_x, start_y = center_x[first], center_y[first]
            relative_x = center_x - start_x
            relative_y = center_y - start_y - slope * relative_x
            province = ((relative_x >= -1.67 * pitch) & (relative_x <= -.52 * pitch)
                        & (abs(relative_y) <= .51 * glyph_height) & (width <= 1.16 * pitch)
                        & (height <= 1.20 * glyph_height))
            if not province.any():
                continue
            glyph_span = bottom[province].max() - top[province].min()
            glyph_width = (left + width)[province].max() - left[province].min()
            if not (.63 * glyph_height <= glyph_span <= 1.43 * glyph_height
                    and .29 * pitch <= glyph_width <= 1.30 * pitch
                    and area[province].sum() >= .15 * pitch * glyph_height):
                continue
            box_left = min(start_x - 1.78 * pitch, left[province].min() - .20 * pitch)
            box_right = max(center_x[last] + .62 * pitch, left[last] + width[last] + .20 * pitch)
            box_top = min(top[row].min(), top[province].min()) - .20 * glyph_height
            box_bottom = max(bottom[row].max(), bottom[province].max()) + .20 * glyph_height
            if (not (0 <= box_left < box_right <= frame_width and 0 <= box_top < box_bottom <= frame_height)
                    or not 2.0 <= (box_right - box_left) / (box_bottom - box_top) <= 5.4):
                continue
            score = error + float(np.std(height[row])) / glyph_height
            if score < best_score:
                best_score = score
                best_box = [int(np.floor(box_left / scale)), int(np.floor(box_top / scale)),
                            min(image.shape[1], int(np.ceil(box_right / scale))),
                            min(image.shape[0], int(np.ceil(box_bottom / scale)))]
    return best_box
