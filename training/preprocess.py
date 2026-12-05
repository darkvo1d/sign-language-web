"""Kaggle asl-signs zip -> data/asl_signs.npz. Reads the zip in place (57 GB extracted).

python preprocess.py path/to/asl-signs.zip
"""
import io
import json
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from features import FEATURES, FRAMES, to_features

OUT = Path(__file__).parent / 'data' / 'asl_signs.npz'
_zip = None


def _open(path):
    global _zip
    _zip = zipfile.ZipFile(path)


def _load(name):
    table = pd.read_parquet(io.BytesIO(_zip.read(name)), columns=['x', 'y', 'z'])
    return to_features(table.to_numpy(np.float32).reshape(-1, 543, 3))


def main(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        rows = pd.read_csv(z.open('train.csv'))
        sign_index = json.loads(z.read('sign_to_prediction_index_map.json'))
    with Pool(initializer=_open, initargs=(zip_path,)) as pool:
        feats = pool.map(_load, rows['path'], chunksize=64)

    ok = [i for i, f in enumerate(feats) if f is not None]
    print(f'{len(ok)} of {len(rows)} clips have a visible hand')
    X = np.stack([feats[i] for i in ok]).astype(np.float16)
    assert X.shape[1:] == (FRAMES, FEATURES)
    OUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(
        OUT, X=X,
        y=rows['sign'].map(sign_index).to_numpy()[ok].astype(np.int16),
        participant=rows['participant_id'].to_numpy()[ok].astype(np.int32),
        signs=np.array(sorted(sign_index, key=sign_index.get)),
    )
    print(f'Saved {OUT} {X.shape}')


if __name__ == '__main__':
    main(sys.argv[1])
