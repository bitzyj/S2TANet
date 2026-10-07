"""Check prepared A/B/label/list data without changing any files or splits."""
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from changedetection.datasets.change_detection import _read_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True)
    args = parser.parse_args()
    root = Path(args.data_root).resolve()
    splits, failures, encodings = {}, [], set()
    for split in ('train', 'val', 'test'):
        path = root / 'list' / (split + '.txt')
        if not path.is_file():
            failures.append(f'Missing {path}')
            continue
        names = [s.strip() for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
        splits[split] = set(names)
        if not names:
            failures.append(f'Empty {split} split')
        if len(set(names)) != len(names):
            failures.append(f'Duplicate filenames in {split}')
        for name in names:
            try:
                for folder in ('A', 'B', 'label'):
                    target = (root / folder / name).resolve()
                    if not target.is_relative_to(root / folder):
                        raise ValueError(f'Filename escapes {folder}: {name}')
                a = _read_image(root / 'A' / name)
                b = _read_image(root / 'B' / name)
                label = _read_image(root / 'label' / name, cv2.IMREAD_GRAYSCALE)
                if a.shape != b.shape or a.shape[:2] != label.shape:
                    raise ValueError(f'Mismatched dimensions: {name}')
                values = set(np.unique(label).tolist())
                encodings.update(values)
                if not values <= {0, 1, 255} or {1, 255} <= values:
                    raise ValueError(f'Label must use 0/1 or 0/255, found {sorted(values)}: {name}')
            except (OSError, ValueError) as exc:
                failures.append(f'{split}: {exc}')
    for left, right in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        overlap = splits.get(left, set()) & splits.get(right, set())
        if overlap:
            failures.append(f'{left}/{right} share {len(overlap)} filenames; check split leakage.')
    print(json.dumps({'root': str(root), 'samples': {k: len(v) for k, v in splits.items()},
                      'label_values': sorted(encodings), 'errors': failures}, indent=2, ensure_ascii=False))
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
