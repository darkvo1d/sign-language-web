"""Kaggle asl-signs -> data/asl_signs.npz, streamed: each clip is fetched from the zip with one range request.

python preprocess.py                      # stream everything from Kaggle (~40 GB transferred, nothing stored)
python preprocess.py --per-sign 50        # quick balanced slice: 50 clips of each of the 250 signs
python preprocess.py --zip asl-signs.zip  # read a zip you already downloaded instead
"""
import argparse
import io
import json
import struct
import time
import zipfile
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from features import FEATURES, FRAMES, to_features

OUT = Path(__file__).parent / 'data' / 'asl_signs.npz'
LOCAL_HEADER = 30  # fixed part of a zip local file header


def kaggle_url():
    """Signed Google Storage URL of the competition zip (valid about a day)."""
    from kaggle.api.kaggle_api_extended import ApiDownloadDataFilesRequest, KaggleApi
    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as client:
        req = ApiDownloadDataFilesRequest()
        req.competition_name = 'asl-signs'
        resp = client.competitions.competition_api_client.download_data_files(req)
        resp.close()
        return resp.url


class Source:
    """Byte ranges from a local file or a URL, refreshing an expired URL and retrying network errors."""

    def __init__(self, path=None):
        self.path, self.url, self.session = path, None, None

    def read(self, start, size):
        if self.path:
            with open(self.path, 'rb') as f:
                f.seek(start)
                return f.read(size)
        for attempt in range(6):
            try:
                if self.url is None:
                    self.url, self.session = kaggle_url(), requests.Session()
                r = self.session.get(self.url, headers={'Range': f'bytes={start}-{start + size - 1}'}, timeout=60)
                if r.status_code in (400, 401, 403):
                    self.url = None  # link expired
                    continue
                r.raise_for_status()
                return r.content
            except requests.RequestException:
                if attempt == 5:
                    raise
                time.sleep(2 ** attempt)
        raise RuntimeError('could not refresh the Kaggle download link')


class RangeFile(io.RawIOBase):
    """Seekable file over a Source, just enough for zipfile to read the central directory."""

    def __init__(self, source, size):
        self.source, self.size, self.pos = source, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = [offset, self.pos + offset, self.size + offset][whence]
        return self.pos

    def readinto(self, buffer):
        n = min(len(buffer), self.size - self.pos)
        if n <= 0:
            return 0
        data = self.source.read(self.pos, n)
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def member_bytes(source, info):
    """One zip member's contents with a single range read (local extra field is rarely over 256 bytes)."""
    want = LOCAL_HEADER + len(info.filename.encode()) + 256 + info.compress_size
    raw = source.read(info.header_offset, want)
    name_len, extra_len = struct.unpack('<HH', raw[26:30])
    start = LOCAL_HEADER + name_len + extra_len
    if start + info.compress_size > len(raw):
        raw = source.read(info.header_offset, start + info.compress_size)
    data = raw[start:start + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        return data
    if info.compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompress(data, -15)
    raise ValueError(f'unsupported compression {info.compress_type} for {info.filename}')


_source = None


def _init(path):
    global _source
    _source = Source(path)


def _load(info):
    table = pd.read_parquet(io.BytesIO(member_bytes(_source, info)), columns=['x', 'y', 'z'])
    return to_features(table.to_numpy(np.float32).reshape(-1, 543, 3))


def open_zip(source):
    size = Path(source.path).stat().st_size if source.path else int(
        requests.head(kaggle_url(), timeout=60).headers['Content-Length'])
    return zipfile.ZipFile(io.BufferedReader(RangeFile(source, size), buffer_size=1 << 20))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--zip', help='local asl-signs.zip; default streams from Kaggle')
    p.add_argument('--per-sign', type=int, help='only this many clips per sign')
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--out', type=Path, default=OUT)
    args = p.parse_args(argv)

    source = Source(args.zip)
    with open_zip(source) as z:
        rows = pd.read_csv(z.open('train.csv'))
        sign_index = json.loads(z.read('sign_to_prediction_index_map.json'))
        if args.per_sign:
            rows = rows.groupby('sign', group_keys=False).head(args.per_sign).reset_index(drop=True)
        infos = [z.getinfo(path) for path in rows['path']]
    print(f'Reading {len(infos)} clips, {sum(i.compress_size for i in infos) / 1e9:.1f} GB to transfer')

    start = time.time()
    feats = []
    with Pool(args.workers, initializer=_init, initargs=(args.zip,)) as pool:
        for n, f in enumerate(pool.imap(_load, infos, chunksize=8), 1):
            feats.append(f)
            if n % 2000 == 0 or n == len(infos):
                rate = n / (time.time() - start)
                print(f'  {n}/{len(infos)} clips, {rate:.0f}/s, ~{(len(infos) - n) / rate / 60:.0f} min left', flush=True)

    ok = [i for i, f in enumerate(feats) if f is not None]
    print(f'{len(ok)} of {len(rows)} clips have a visible hand')
    X = np.stack([feats[i] for i in ok]).astype(np.float16)
    assert X.shape[1:] == (FRAMES, FEATURES)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out, X=X,
        y=rows['sign'].map(sign_index).to_numpy()[ok].astype(np.int16),
        participant=rows['participant_id'].to_numpy()[ok].astype(np.int32),
        signs=np.array(sorted(sign_index, key=sign_index.get)),
    )
    print(f'Saved {args.out} {X.shape}')


if __name__ == '__main__':
    main()
