from pathlib import Path
from PIL import Image
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'assets' / 'wrong-floor-atlas.png'
OUT = ROOT / 'assets' / 'sprites'
OUT.mkdir(parents=True, exist_ok=True)

im = Image.open(SRC).convert('RGBA')
arr = np.array(im)
labels, _ = ndimage.label(arr[:, :, 3] > 24, structure=np.ones((3, 3), dtype=int))

SPRITES = {
    'elevator-shell': [1],
    'lever-base': [2],
    'frog-orchestra': [3],
    'closed-doors': [4],
    'lever-loose': [5],
    'floor-dial': [6],
    'giant-tea-break': [7, 13],
    'cloud-laundry': [8],
    'cat-office': [9],
    'moon-lost-found': [12],
    'envelope-rest': [16],
    'envelope-run': [19],
    'ticket': [20],
    'envelope-peek': [21],
    'bell': [24],
}

for name, ids in SPRITES.items():
    mask = np.isin(labels, ids)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise RuntimeError(f'No pixels for {name}: {ids}')
    pad = 8
    x0, x1 = max(0, xs.min()-pad), min(arr.shape[1], xs.max()+pad+1)
    y0, y1 = max(0, ys.min()-pad), min(arr.shape[0], ys.max()+pad+1)
    crop = arr[y0:y1, x0:x1].copy()
    local = mask[y0:y1, x0:x1]
    crop[~local] = 0
    Image.fromarray(crop, 'RGBA').save(OUT / f'{name}.png', optimize=True)
    print(name, (x0, y0, x1-x0, y1-y0), int(local.sum()))
