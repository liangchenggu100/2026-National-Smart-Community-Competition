"""Reuse saved meter annotations when their source directory has moved."""
import json


def existing_annotations(default, source, session_name):
    if default.is_file():
        return default
    candidates = []
    for directory in default.parent.parent.iterdir() if default.parent.parent.is_dir() else ():
        if not directory.name.startswith(session_name + '_'):
            continue
        path = directory / 'annotations.json'
        if path.is_file() and json.loads(path.read_text(encoding='utf-8')).get('source') == str(source):
            candidates.append(path)
    if len(candidates) > 1:
        raise ValueError('该原图目录对应多份历史标注，请先核对：' + str(source))
    return candidates[0] if candidates else default
