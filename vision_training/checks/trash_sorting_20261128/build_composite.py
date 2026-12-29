# -*- coding: utf-8 -*-
"""用户11-28给的7张合成贴纸图 → 640×480 训练图 + 贴纸真值（Claude 逐张看图核对；第7张有害桶看不清不用）。"""
import json, hashlib, cv2
from pathlib import Path
VT = Path('/home/mowen/newznzc_ws/vision_training')
A = VT/'annotations/trash_sorting_20261121'
OUT = A/'composite_20261128'/'images'; OUT.mkdir(parents=True, exist_ok=True)
CAT = json.load(open(str(VT/'models/trash_sorting_reader/20261127_000810_10n4y1tg/model.json')))['waste_categories']
TRUTH = {1: {'kitchen_bin': '鱼骨', 'recyclable_bin': '废胶卷'},
         2: {'kitchen_bin': '剩饭', 'hazardous_bin': '水银温度计', 'other_bin': '废弃眼镜', 'recyclable_bin': '纸箱'},
         3: {'other_bin': '贝壳', 'kitchen_bin': '面包', 'recyclable_bin': '易拉罐'},
         4: {'other_bin': '废弃眼镜', 'kitchen_bin': '剩饭', 'recyclable_bin': '纸箱'},
         5: {'kitchen_bin': '果核', 'hazardous_bin': '纽扣电池', 'other_bin': '烟头', 'recyclable_bin': '塑料瓶'},
         6: {'other_bin': '烟头', 'kitchen_bin': '果核', 'recyclable_bin': '塑料瓶'},
         7: {'kitchen_bin': '鱼骨', 'recyclable_bin': '废胶卷'}}
rows = json.load(open(str(VT/'checks/trash_sorting_20261128/composite_cards.json')))
images = []
for r in rows:
    path = OUT/('composite_%d.png' % r['index'])
    cv2.imwrite(str(path), cv2.resize(cv2.imread(r['source']), (640, 480), interpolation=cv2.INTER_AREA))
    objs = []
    for b in r['bins']:
        name = TRUTH[r['index']].get(b['bin_type'])
        if name and b['card']:
            objs.append({'label': 'waste_sticker', 'bbox': b['card'], 'waste_name': name, 'waste_category': CAT[name],
                         'annotation_method': 'white_card_auto_box_claude_visual_truth_20261128'})
    images.append({'image': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'width': 640, 'height': 480,
                   'reviewed': True, 'reviewed_by': 'claude_visual_20261128_user_composite', 'source_group': 'user_composite_20261128',
                   'source_file': Path(r['source']).name, 'objects': objs})
base = json.load(open(str(A/'annotations_field_20261128_both_lidonly.json')))
base['images'] = base['images'] + images
base['labeling_round'] = base['labeling_round'] + '_plus_user_composite_20261128'
(A/'annotations_field_20261128_composite.json').write_text(json.dumps(base, ensure_ascii=False, indent=1))
print('合成图贴纸', sum(len(i['objects']) for i in images), '个；总图', len(base['images']))
