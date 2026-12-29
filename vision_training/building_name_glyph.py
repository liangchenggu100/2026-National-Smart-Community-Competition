#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Locate the printed 大厦 suffix and read any two preceding Han characters."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import cv2
import numpy as np

import building_characters as glyph

FORMAT = 'building_name_han_glyph_v1'


def load_reader(directory):
    metadata = json.loads((Path(directory) / 'model.json').read_text())
    if metadata.get('format') != FORMAT:
        raise ValueError('楼名汉字读图器格式不符')
    reader = glyph.load_reader(metadata['character_model'])
    chars = reader[0]['characters']
    fonts = int(metadata.get('localization_font_count', len(reader[0]['training_fonts'])))
    if not 1 <= fonts <= len(reader[0]['training_fonts']):
        raise ValueError('Invalid suffix localization font count')
    indices = [i * len(chars) + chars.index(c) for c in '大厦' for i in range(fonts)]
    return {'glyph_reader': reader, 'suffix_templates': reader[1][indices], 'suffix_font_count': fonts}, metadata


def overlap(first, second):
    a, b, c, d = first
    x, y, r, s = second
    intersection = max(0., min(c, r) - max(a, x)) * max(0., min(d, s) - max(b, y))
    return intersection / max(1., min((c - a) * (d - b), (r - x) * (s - y)))


def line_quad(first, second, padding=1.):
    x, y, w, h = first
    a, b, c, d = second
    center = np.array([x + w / 2., y + h / 2.], np.float32)
    advance = np.array([a + c / 2. - center[0], b + d / 2. - center[1]], np.float32)
    pitch = float(np.linalg.norm(advance))
    vertical = np.array([-advance[1], advance[0]], np.float32) / pitch * (max(h, d) * padding + 2)
    return np.array([center - 2.5 * advance - .5 * vertical,
                     center + 1.5 * advance - .5 * vertical,
                     center + 1.5 * advance + .5 * vertical,
                     center - 2.5 * advance + .5 * vertical], np.float32)


def quad_box(quad, shape):
    height, width = shape[:2]
    return [max(0., float(quad[:, 0].min())), max(0., float(quad[:, 1].min())),
            min(float(width), float(quad[:, 0].max())), min(float(height), float(quad[:, 1].max()))]


def suffix_proposals(frame, reader, metadata):
    """Find suffix glyphs by shape across the image, independent of old name classes."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    proposals = []
    fonts = reader['suffix_font_count']
    for threshold in (90, 120, 150, 180):
        contours, _ = cv2.findContours(cv2.inRange(gray, 0, threshold),
                                      cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        boxes, features = [], []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if not (8 <= h <= height * .20 and 6 <= w and .35 <= w / float(h) <= 1.5):
                continue
            if cv2.contourArea(contour) < w * h * .07:
                continue
            patch = gray[max(0, y - 1):min(height, y + h + 1),
                         max(0, x - 1):min(width, x + w + 1)]
            features.append(glyph.feature(patch))
            boxes.append((x, y, w, h))
        if not features:
            continue
        scores = np.asarray(features).dot(reader['suffix_templates'].T).reshape(len(features), 2, fonts).max(axis=2)
        pairs = []
        for i in np.argsort(-scores[:, 0])[:20]:
            x, y, w, h = boxes[i]
            for j in np.argsort(-scores[:, 1])[:20]:
                a, b, c, d = boxes[j]
                dx, dy = a + c / 2. - x - w / 2., b + d / 2. - y - h / 2.
                if not (.7 * max(h, d) < dx < 1.5 * max(h, d) and
                        abs(dy) < .30 * max(h, d) and min(h, d) > .65 * max(h, d)):
                    continue
                score = float(min(scores[i, 0], scores[j, 1]))
                if score < metadata.get('minimum_suffix_similarity', .72):
                    continue
                quad = line_quad(boxes[i], boxes[j])
                if quad[:, 0].min() < 0 or quad[:, 0].max() >= width or quad[:, 1].min() < 0:
                    continue
                pairs.append({'quad': quad, 'suffix_similarity': score,
                              'suffix_boxes': [boxes[i], boxes[j]], 'threshold': threshold,
                              'bbox': quad_box(quad, frame.shape)})
        # Keep one suffix interpretation per physical nameplate per threshold.
        kept = []
        for pair in sorted(pairs, key=lambda item: item['suffix_similarity'], reverse=True):
            if not any(overlap(pair['bbox'], old['bbox']) >= .6 for old in kept):
                kept.append(pair)
        proposals.extend(kept[:3])
    return proposals


def extract_line(frame, quad):
    transform = cv2.getPerspectiveTransform(np.float32(quad),
                                            np.float32([[0, 0], [255, 0], [255, 63], [0, 63]]))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.warpPerspective(gray, transform, (256, 64), borderValue=255)


def character_canvas(frame, quad):
    # Extend half a character at either end before finding the inter-character
    # gaps. Extrapolating the suffix pitch alone can cut a wide first glyph.
    advance = (quad[1] - quad[0]) / 4.
    expanded = np.float32([quad[0] - .5 * advance, quad[1] + .5 * advance,
                           quad[2] + .5 * advance, quad[3] - .5 * advance])
    transform = cv2.getPerspectiveTransform(expanded, np.float32([[0, 0], [319, 0], [319, 63], [0, 63]]))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    patch = cv2.warpPerspective(gray, transform, (320, 64), borderValue=255)
    threshold, ink = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink[patch > min(160., max(100., threshold))] = 0
    # Thin paper borders spanning the entire word are not glyph strokes.
    border_rows = (ink[:, 32:288] > 0).mean(axis=1) > .85
    clean = patch.copy()
    clean[border_rows] = 255
    ink[border_rows] = 0
    projection = (ink > 0).sum(axis=0)
    boundaries = []
    for target in (32, 96, 160, 224, 288):
        positions = np.arange(max(0, target - 20), min(320, target + 21))
        value = projection[positions] + .035 * abs(positions - target)
        boundaries.append(int(positions[int(value.argmin())]))
    return clean, boundaries


def extract_characters(frame, quad, leading_boundary=None):
    clean, boundaries = character_canvas(frame, quad)
    if leading_boundary is not None:
        boundaries[0] = min(boundaries[0], max(0, int(leading_boundary)))
    return [clean[:, boundaries[i]:boundaries[i + 1]] for i in range(4)]


def first_character_crop_support(frame, quad, character, reader, leading_boundary=None):
    """Score a small geometry neighborhood for an OCR-proposed existing glyph."""
    character_metadata, templates = reader['glyph_reader']
    characters = character_metadata['characters']
    if character not in characters:
        return {'candidate': character, 'votes': 0, 'total': 0, 'mean_similarity': 0., 'crops': []}
    canvas, boundaries = character_canvas(frame, quad)
    left, right = boundaries[:2]
    if leading_boundary is not None:
        left = min(left, max(0, int(leading_boundary)))
    boxes = []
    for start_delta in (4, 8, 12, 16):
        for end_delta in (8, 12, 16, 20):
            start = max(0, left + start_delta)
            end = min(canvas.shape[1], right - end_delta)
            if end - start >= 40:
                boxes.append((start, end))
    if not boxes:
        return {'candidate': character, 'votes': 0, 'total': 0, 'mean_similarity': 0., 'crops': []}
    features = np.asarray([glyph.feature(canvas[:, start:end]) for start, end in boxes])
    ranking, scores = glyph.predict(features, templates, characters,
                                    len(character_metadata['training_fonts']))
    crops = []
    for (start, end), order, values in zip(boxes, ranking, scores):
        winner = characters[int(order[0])]
        crops.append({'left': start, 'right': end, 'candidate': winner,
                      'similarity': float(values[order[0]]),
                      'margin': float(values[order[0]] - values[order[1]])})
    matching = [item for item in crops if item['candidate'] == character]
    return {'candidate': character, 'votes': len(matching), 'total': len(crops),
            'mean_similarity': float(np.mean([item['similarity'] for item in matching])) if matching else 0.,
            'crops': crops}


def refine_leading_crop(frame, reading, reader, metadata):
    """Recover a leading radical cut off by a narrow first whitespace boundary."""
    options = metadata.get('leading_crop_refinement') or {}
    if not options.get('enabled'):
        return reading
    boundaries = (0, 12)
    quad = np.float32(reading['quad'])
    patches = [extract_characters(frame, quad, boundary)[0] for boundary in boundaries]
    character_metadata, templates = reader['glyph_reader']
    characters = character_metadata['characters']
    ranks, scores = glyph.predict(np.asarray([glyph.feature(p) for p in patches]), templates,
                                  characters, len(character_metadata['training_fonts']))
    selected = max(range(len(boundaries)), key=lambda i: scores[i, ranks[i, 0]])
    rank, values = ranks[selected], scores[selected]
    similarity = float(values[rank[0]])
    margin = float(values[rank[0]] - values[rank[1]])
    before = reading['characters'][0]['alternatives'][0]['similarity']
    candidate = characters[int(rank[0])]
    if (candidate == reading['candidate'][0] or
            similarity < float(options.get('minimum_similarity', .80)) or
            similarity - before < float(options.get('minimum_gain', .03)) or
            margin < float(options.get('minimum_margin', .015))):
        return reading
    reading.update(segmented_candidate=reading['candidate'], segmented_score=reading['score'],
                   leading_crop_left_boundary=boundaries[selected],
                   leading_crop_refinement={'original_character': reading['candidate'][0],
                                            'chosen_character': candidate,
                                            'similarity_gain': similarity - before,
                                            'chosen_margin': margin},
                   candidate=candidate + reading['candidate'][1:],
                   name=candidate + reading['candidate'][1:])
    reading['characters'] = list(reading['characters'])
    reading['characters'][0] = dict(candidate=candidate, source='wider_first_character_crop',
        alternatives=[dict(character=characters[int(i)], similarity=float(values[i])) for i in rank])
    second = reading['characters'][1]['alternatives']
    reading['score'] = (similarity + second[0]['similarity']) / 2.
    reading['margin'] = (margin + second[0]['similarity'] - second[1]['similarity']) / 2.
    advance = (quad[1] - quad[0]) / 4.
    offset = boundaries[selected] / 319. * 5. - .5
    reading['nameplate_bbox'] = quad_box(np.vstack([quad, quad[0] + offset * advance,
                                                   quad[3] + offset * advance]), frame.shape)
    return reading


def refine_prefix(frame, reading, reader, metadata):
    """Resolve close glyph ranks only with two agreeing OCR views and shape support."""
    options = metadata.get('ocr_refinement') or {}
    if not options.get('enabled'):
        return reading
    margin_limit = float(options.get('ambiguous_margin', .04))
    ambiguous = []
    for index, item in enumerate(reading['characters'][:2]):
        alternatives = item['alternatives']
        if len(alternatives) >= 2 and alternatives[0]['similarity'] - alternatives[1]['similarity'] < margin_limit:
            ambiguous.append(index)
    if not ambiguous:
        return reading
    from building_name_ocr import located_prefix, read_prepared_line
    started = time.monotonic()
    deadline = started + max(0., float(options.get('timeout_s', .6)))
    parts = extract_characters(frame, np.float32(reading['quad']), reading.get('leading_crop_left_boundary'))
    views = [('rectified_line', extract_line(frame, reading['quad'])),
             ('normalized_characters', np.hstack([255 - glyph.normalize(p) for p in parts]))]
    suffix_observed = reading['source'] == 'observed_suffix_shapes'
    def read_view(view):
        label, patch = view
        remaining = deadline - time.monotonic()
        if remaining <= .01:
            return {'view': label, 'text': '', 'score': 0., 'prefix': None, 'error': 'ocr_timeout'}
        result = dict(read_prepared_line(patch, remaining, options.get('traineddata')))
        result.update(view=label, prefix=located_prefix(result['text'], suffix_observed))
        return result
    # Independent OCR views run together, each with one native thread and the
    # same deadline, rather than adding two process startup times per frame.
    with ThreadPoolExecutor(max_workers=2) as executor:
        evidence = list(executor.map(read_view, views))
    corrections = []
    reading['ocr_refinement'] = {'views': evidence, 'corrections': corrections,
                                 'elapsed_s': round(time.monotonic() - started, 4)}
    crop_options = options.get('crop_consensus') or {}
    line_prefix = evidence[0].get('prefix') if evidence else None
    current = reading['candidate'][:2]
    if (crop_options.get('enabled') and line_prefix and line_prefix[0] != current[0] and
            0 in ambiguous and evidence[0].get('score', 0.) >= float(crop_options.get('minimum_line_score', .48))):
        support = first_character_crop_support(frame, np.float32(reading['quad']), line_prefix[0],
                                                reader, reading.get('leading_crop_left_boundary'))
        baseline_similarity = reading['characters'][0]['alternatives'][0]['similarity']
        support['score_gain'] = support['mean_similarity'] - baseline_similarity
        reading['ocr_refinement']['crop_consensus'] = support
        if (support['votes'] >= int(crop_options.get('minimum_votes', 3)) and
                support['mean_similarity'] >= float(crop_options.get('minimum_similarity', .82)) and
                support['score_gain'] >= float(crop_options.get('minimum_gain', .01))):
            prior = current[0]
            reading.update(glyph_candidate=reading['candidate'], glyph_score=reading['score'],
                           name=line_prefix[0] + current[1] + '大厦',
                           candidate=line_prefix[0] + current[1] + '大厦',
                           score=(support['mean_similarity'] +
                                  reading['characters'][1]['alternatives'][0]['similarity']) / 2.,
                           method='glyph_with_rectified_ocr_and_narrow_crop_consensus')
            reading['characters'] = [dict(item) for item in reading['characters']]
            reading['characters'][0] = dict(candidate=line_prefix[0], source='ocr_and_narrow_crop_consensus',
                previous_candidate=prior,
                alternatives=[{'character': line_prefix[0], 'similarity': support['mean_similarity']},
                              {'character': prior, 'similarity': baseline_similarity}])
            corrections.append({'index': 0, 'from': prior, 'to': line_prefix[0],
                                'source': 'rectified_ocr_and_narrow_crop_consensus',
                                'crop_votes': support['votes'], 'crop_total': support['total'],
                                'mean_similarity': support['mean_similarity'],
                                'score_gain': support['score_gain']})
    current = reading['candidate'][:2]
    if len(evidence) != 2 or not all(item.get('prefix') for item in evidence):
        return reading
    scores = [item['score'] for item in evidence]
    if min(scores) < float(options.get('minimum_view_score', .45)) or max(scores) < float(options.get('minimum_best_view_score', .65)):
        return reading
    character_metadata, templates = reader['glyph_reader']
    characters = character_metadata['characters']
    prefix = list(current)
    selected_similarities = [item['alternatives'][0]['similarity'] for item in reading['characters'][:2]]
    for index in ambiguous:
        proposed = evidence[0]['prefix'][index]
        if proposed != evidence[1]['prefix'][index] or proposed == prefix[index] or proposed not in characters:
            continue
        offset = characters.index(proposed)
        indices = np.arange(len(character_metadata['training_fonts'])) * len(characters) + offset
        similarity = float(templates[indices].dot(glyph.feature(parts[index])).max())
        gap = selected_similarities[index] - similarity
        if similarity < float(options.get('minimum_glyph_similarity', .80)) or gap > float(options.get('maximum_glyph_gap', .05)):
            continue
        corrections.append({'index': index, 'from': prefix[index], 'to': proposed,
                            'glyph_similarity': similarity, 'glyph_gap': gap})
        prefix[index] = proposed
        selected_similarities[index] = similarity
    if corrections:
        reading.update(glyph_candidate=reading['candidate'], glyph_score=reading['score'],
                       glyph_margin=reading['margin'], margin=0.,
                       candidate=''.join(prefix) + '大厦', name=''.join(prefix) + '大厦',
                       score=sum(selected_similarities) / 2.,
                       method='arbitrary_two_Han_glyphs_plus_大厦_with_ocr_crosscheck')
        reading['characters'] = [dict(item) for item in reading['characters']]
        for correction in corrections:
            reading['characters'][correction['index']].update(
                glyph_candidate=correction['from'], candidate=correction['to'],
                chosen_similarity=correction['glyph_similarity'], source='two_ocr_views_and_close_glyph')
    return reading


def read_scene(frame, reader, metadata, detector_boxes=()):
    started = time.monotonic()
    proposals = suffix_proposals(frame, reader, metadata)
    groups = []
    for proposal in sorted(proposals, key=lambda item: item['suffix_similarity'], reverse=True):
        group = next((g for g in groups if overlap(g[0]['bbox'], proposal['bbox']) >= .6), None)
        if group is None:
            groups.append([proposal])
        else:
            group.append(proposal)
    # A detected nameplate can still provide the first candidate if the suffix is
    # blurred. It is not allowed to restore an answer from the historical 24 names.
    if not groups:
        for box in detector_boxes[:2]:
            x, y, r, b = [float(v) for v in box]
            crop = frame[max(0, int(y)):int(b), max(0, int(x)):int(r)]
            if not crop.size or float(crop.std()) < 8.:
                continue
            groups.append([{'quad': np.float32([[x, y], [r, y], [r, b], [x, b]]),
                            'bbox': list(box), 'suffix_similarity': 0., 'threshold': None,
                            'source': 'detector_box_first_candidate'}])
    if not groups:
        return {'candidate': None, 'name': None, 'score': 0., 'margin': 0.,
                'reason': 'no_nameplate_or_suffix_pixels', 'format': FORMAT,
                'first_candidate_output': False, 'elapsed_s': time.monotonic() - started}

    candidates = []
    character_metadata, templates = reader['glyph_reader']
    characters = character_metadata['characters']
    for group in groups[:3]:
        variants, features = [], []
        for proposal in group:
            for padding in ((1., 1.15) if proposal.get('suffix_boxes') else (1.,)):
                quad = (line_quad(*proposal['suffix_boxes'], padding=padding)
                        if proposal.get('suffix_boxes') else proposal['quad'])
                variants.append({'quad': quad, 'bbox': quad_box(quad, frame.shape), 'proposal': proposal})
                features.extend(glyph.feature(patch) for patch in extract_characters(frame, quad))
        ranking, scores = glyph.predict(np.asarray(features), templates, characters,
                                         len(character_metadata['training_fonts']))
        rows = []
        for index, variant in enumerate(variants):
            chosen = ranking[index * 4:(index + 1) * 4]
            values = scores[index * 4:(index + 1) * 4]
            prefix = ''.join(characters[int(row[0])] for row in chosen[:2])
            similarities = [float(value[int(row[0])]) for value, row in zip(values, chosen)]
            margins = [float(value[int(row[0])] - value[int(row[1])]) for value, row in zip(values, chosen)]
            rows.append({'candidate': prefix + '大厦', 'score': sum(similarities[:2]) / 2.,
                         'margin': sum(margins[:2]) / 2.,
                         'suffix_reading': ''.join(characters[int(row[0])] for row in chosen[2:]),
                         'suffix_similarity': variant['proposal']['suffix_similarity'],
                         'bbox': variant['bbox'], 'quad': variant['quad'].tolist(),
                         'characters': [{'candidate': characters[int(row[0])],
                                         'alternatives': [{'character': characters[int(i)],
                                                           'similarity': float(value[int(i)])} for i in row]}
                                        for row, value in zip(chosen, values)],
                         'source': variant['proposal'].get('source', 'observed_suffix_shapes')})
        counts = Counter(row['candidate'] for row in rows)
        names = sorted(counts, key=lambda name: (counts[name],
                       max(row['score'] for row in rows if row['candidate'] == name)), reverse=True)
        best = max((row for row in rows if row['candidate'] == names[0]), key=lambda row: row['score'])
        candidates.append(dict(best, variant_votes=counts[names[0]], variant_total=len(rows),
                               variant_reads=[{k: row[k] for k in ('candidate', 'score', 'suffix_reading')} for row in rows]))
    candidates.sort(key=lambda row: (row['suffix_similarity'], row['variant_votes'] / float(row['variant_total']),
                                     row['score']), reverse=True)
    best = dict(candidates[0])
    best.update(name=best['candidate'], nameplate_bbox=best.pop('bbox'), format=FORMAT,
                first_candidate_output=True, score_is_probability=False,
                dictionary_name_matching=False, method='arbitrary_two_Han_glyphs_plus_大厦',
                candidates=[{k: row[k] for k in ('candidate', 'score', 'variant_votes', 'variant_total')}
                            for row in candidates],
                elapsed_s=round(time.monotonic() - started, 4))
    best = refine_leading_crop(frame, best, reader, metadata)
    best = refine_prefix(frame, best, reader, metadata)
    best['elapsed_s'] = round(time.monotonic() - started, 4)
    return best


def read_name(reader, metadata, frame, box):
    return read_scene(frame, reader, metadata, [box])
