import json

import numpy as np
import pytest

from features import FEATURES, FRAMES, LEFT, POSE, RIGHT, to_features


def clip(frames=20, right_hand=True, left_hand=False, shift=0.0, size=1.0):
    rng = np.random.default_rng(0)
    data = np.full((frames, 543, 3), np.nan, np.float32)
    shoulders = np.array([[0.6, 0.6], [0.4, 0.6]])
    pose = np.vstack([[0.5, 0.4], shoulders, rng.random((4, 2))])
    data[:, POSE, :2] = pose * size + shift
    hand = rng.random((frames, 21, 2)) * 0.2 + 0.4
    if right_hand:
        data[:, RIGHT, :2] = hand * size + shift
    if left_hand:
        data[:, LEFT, :2] = hand * size + shift
    return data


def test_shape_and_no_nan():
    f = to_features(clip(frames=7))
    assert f.shape == (FRAMES, FEATURES) and np.isfinite(f).all()


def test_no_hand_gives_none():
    assert to_features(clip(right_hand=False)) is None


def test_ignores_position_and_size():
    assert np.allclose(to_features(clip()), to_features(clip(shift=0.3, size=2.0)), atol=1e-5)


def test_left_handed_clip_is_mirrored_into_right_slot():
    f = to_features(clip(right_hand=False, left_hand=True)).reshape(FRAMES, -1, 2)
    assert (f[:, :21] == 0).all() and (f[:, 21:42] != 0).any()


def test_member_bytes_matches_zipfile(tmp_path):
    import zipfile
    from preprocess import Source, member_bytes, open_zip
    path = tmp_path / 'a.zip'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('deflated/x.bin', b'hello ' * 5000, compress_type=zipfile.ZIP_DEFLATED)
        z.writestr('stored.bin', b'raw bytes', compress_type=zipfile.ZIP_STORED)
    source = Source(path)
    with open_zip(source) as z:
        for name in ['deflated/x.bin', 'stored.bin']:
            assert member_bytes(source, z.getinfo(name)) == z.read(name)


def test_model_trains_and_exports(tmp_path):
    """End to end on fake data: GPU (if present) training loop, checkpoint and ONNX export."""
    pytest.importorskip('onnx')
    from train import main
    rng = np.random.default_rng(0)
    n = 120
    np.savez(tmp_path / 'fake.npz', X=rng.random((n, FRAMES, FEATURES)).astype(np.float16),
             y=rng.integers(0, 3, n).astype(np.int16), participant=np.arange(n) % 4,
             signs=np.array(['a', 'b', 'c']))
    main(['--data', str(tmp_path / 'fake.npz'), '--out', str(tmp_path / 'runs'),
          '--export', str(tmp_path / 'models'), '--epochs', '1', '--batch', '32', '--val-people', '1'])
    meta = json.loads((tmp_path / 'models' / 'word-signs.json').read_text())
    assert meta['signs'] == ['a', 'b', 'c'] and (tmp_path / 'models' / 'word-signs.onnx').stat().st_size > 0
