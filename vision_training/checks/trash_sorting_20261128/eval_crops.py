# -*- coding: utf-8 -*-
"""贴纸名称：在留出的现场轮次上，用真值贴纸框按轮次合帧判（与 worker 同 pooled_reading），只评读图器。"""
import sys, json, collections
from pathlib import Path
import cv2
sys.path.insert(0, '/home/mowen/newznzc_ws/vision_training')
import trash_sorting
A = Path('/home/mowen/newznzc_ws/vision_training/annotations/trash_sorting_20261121')
TEST_RUNS = ('20261125_174519', '20261126_020958', '20261127_131331', '20261127_182500')
def cases():
    groups = collections.defaultdict(list)
    for name in ('annotations_field_20261127_all.json', 'annotations_field_20261128_both.json'):
        for im in json.load(open(str(A/name)))['images']:
            if '/runs/' not in im['image']: continue
            run = im['image'].split('/runs/')[1].split('/')[0]
            if run not in TEST_RUNS: continue
            for o in im['objects']:
                if 'waste_name' in o:
                    groups[(run, o['waste_name'])].append((im['image'], tuple(o['bbox'])))
    return {k: sorted(set(v)) for k, v in groups.items()}
def evaluate(reader_dir, verbose=True):
    reader = trash_sorting.load_reader(Path(reader_dir)); ok = 0; rows = []
    for (run, truth), items in sorted(cases().items()):
        crops = [(cv2.imread(p), b) for p, b in items]
        name, score, d = trash_sorting.pooled_reading(reader, crops)
        ok += name == truth; rows.append((run, truth, name, score))
        if verbose: print('  %s %-8s → %-8s %.3f %s' % (run, truth, name, score or 0, '对' if name == truth else '错'))
    print('贴纸 %d/%d' % (ok, len(rows))); return ok, len(rows)
if __name__ == '__main__':
    evaluate(sys.argv[1])
