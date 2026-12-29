"""Audit the active glyph vocabulary, without inference, training or index edits."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'vision_training'))
import building_characters


def gb2312_levels():
    first, second = [], []
    for high in range(0xb0, 0xf8):
        for low in range(0xa1, 0xff):
            try:
                character = bytes([high, low]).decode('gb2312')
            except UnicodeDecodeError:
                continue
            if '\u4e00' <= character <= '\u9fff':
                (first if high <= 0xd7 else second).append(character)
    if len(first) != 3755 or len(second) != 3008:
        raise ValueError('GB2312 codec did not produce the expected two Han levels')
    return first, second


def main():
    out = Path(__file__).resolve().parent
    index = ROOT / 'vision_training/latest_building_fire_reader.json'
    index_bytes = index.read_bytes()
    bundle = json.loads(index_bytes.decode('utf-8'))
    name_model = Path(bundle['name_reader'])
    name_meta = json.loads((name_model / 'model.json').read_text())
    directory = Path(name_meta['character_model'])
    metadata, templates = building_characters.load_reader(directory)
    characters = metadata['characters']
    vocabulary = set(characters)
    first, second = gb2312_levels()
    comparisons = {}
    for label, reference in [('gb2312_level1', first), ('gb2312_level2', second),
                              ('gb2312_all_han', first + second)]:
        missing = [c for c in reference if c not in vocabulary]
        comparisons[label] = dict(total=len(reference), covered=len(reference) - len(missing),
                                  missing_count=len(missing), missing_characters=''.join(missing))
        (out / ('missing_' + label + '.txt')).write_text('\n'.join(missing) + '\n')
    # Metadata coverage is different from performance. Check every declared
    # font/character feature block is present, finite and non-empty.
    norms = np.linalg.norm(templates, axis=1)
    duplicates = []
    for font_index, font in enumerate(metadata['training_fonts']):
        seen = {}
        for i, character in enumerate(characters):
            feature_hash = hashlib.sha256(templates[font_index * len(characters) + i].tobytes()).hexdigest()
            if feature_hash in seen:
                duplicates.append(dict(font=font, first=seen[feature_hash], second=character))
            seen[feature_hash] = character
    declared_duplicates = [c for c, n in Counter(characters).items() if n != 1]
    reference = json.loads((ROOT / 'vision_training/checks/building_random_characters_20261128/'
                            'local_character_coverage.json').read_text())
    names = set()
    replay = json.loads((out.parent / 'optimization/refined_full_pipeline_evaluation.json').read_text())
    names.update(r['truth'] for r in replay['rows'])
    for review in (ROOT / 'vision_training/checks/building_fire').glob('*/review.json'):
        row = json.loads(review.read_text())
        name = row.get('expected_name') or row.get('truth_name')
        if name:
            names.add(name)
    known_names = [dict(name=name, missing_characters=''.join(sorted(set(name) - vocabulary)))
                   for name in sorted(names)]
    illustrative = []
    for character in '皑蔼锄胳咙筐眨峦凛暄樾玥珺琰璞璟翊':
        illustrative.append(dict(character=character, in_active_vocabulary=character in vocabulary,
                                 codepoint='U+%04X' % ord(character)))
    report = dict(
        scope='Vocabulary and template integrity only; not OCR accuracy or official elementary-school-list certification',
        reference_basis='Python gb2312 codec: B0A1-D7F9 first level (3755), D8A1-F7FE second level (3008)',
        official_primary_school_list_verified=False,
        default_index_sha256=hashlib.sha256(index_bytes).hexdigest(),
        active_name_model=str(name_model), active_character_model=str(directory),
        character_count=len(characters), unique_character_count=len(vocabulary),
        training_fonts=metadata['training_fonts'], template_count=len(templates),
        expected_template_count=len(characters) * len(metadata['training_fonts']),
        template_shape=list(templates.shape), all_templates_finite=bool(np.isfinite(templates).all()),
        empty_template_count=int((norms < 1.e-8).sum()), template_norm_range=[float(norms.min()), float(norms.max())],
        duplicate_declared_characters=declared_duplicates, within_font_duplicate_templates=duplicates,
        matches_original_ocr_coverage=set(reference['characters']) == vocabulary,
        comparisons=comparisons, known_development_names=known_names,
        known_name_count=len(names), known_names_with_missing_characters=sum(bool(r['missing_characters']) for r in known_names),
        illustrative_characters=illustrative,
        inference_limitation='Glyph prefix predictions and OCR corrections are both restricted to the active glyph vocabulary; unsupported Han characters cannot be emitted correctly.',
        training_performed=False, default_index_unchanged=index.read_bytes() == index_bytes,
    )
    (out / 'supported_characters.txt').write_text('\n'.join(characters) + '\n')
    (out / 'coverage_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in (
        'comparisons', 'known_development_names', 'illustrative_characters')}, ensure_ascii=False, indent=2))
    print('Coverage:', {k: {a: b for a, b in v.items() if a != 'missing_characters'}
                        for k, v in comparisons.items()})
    print('Report:', out / 'coverage_audit.json')


if __name__ == '__main__':
    main()
