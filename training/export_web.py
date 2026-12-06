"""Files the web page needs besides the model: demo clips to replay, and a JS/Python parity fixture.

python export_web.py
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from features import LEFT, POSE, RIGHT, to_features

HERE = Path(__file__).parent
MODELS = HERE.parent / 'models'
DEMO = ['please', 'water', 'hungry', 'food', 'happy', 'now']


def demo_clips():
    """For each demo sign, the held-out clip the model is most sure about (features: 32 frames x 49 points)."""
    d = np.load(HERE / 'data' / 'asl_signs.npz')
    meta = json.loads((MODELS / 'word-signs.json').read_text())
    signs = list(d['signs'])
    session = ort.InferenceSession(str(MODELS / 'word-signs.onnx'))
    unseen = np.isin(d['participant'], meta['val_participants'])
    out = {}
    for sign in DEMO:
        c = signs.index(sign)
        clips = d['X'][unseen & (d['y'] == c)].astype(np.float32)
        logits = np.concatenate([session.run(None, {'landmarks': x[None]})[0] for x in clips])
        prob = np.exp(logits - logits.max(1, keepdims=True))
        best = clips[(prob[:, c] / prob.sum(1)).argmax()]
        out[sign] = np.round(best.reshape(len(best), -1, 2), 3).tolist()
    (MODELS / 'demo-signs.json').write_text(json.dumps(out, separators=(',', ':')))


def parity_fixture():
    """Raw frames in the browser's layout plus Python's features, so tests/word-features.test.js can compare."""
    rng = np.random.default_rng(1)
    cases = []
    for left_handed, frames in [(False, 9), (True, 40)]:
        raw = np.full((frames, 543, 3), np.nan, np.float32)
        raw[:, POSE, :2] = rng.random((frames, 7, 2))
        hand = LEFT if left_handed else RIGHT
        raw[1:, hand, :2] = rng.random((frames - 1, 21, 2))  # first frame has no hand: must be dropped
        if not left_handed:
            raw[3:5, LEFT, :2] = rng.random((2, 21, 2))
        browser = [{k: (None if np.isnan(raw[f, s, 0]).all() else raw[f, s, :2].round(6).tolist())
                    for k, s in [('left', LEFT), ('right', RIGHT), ('pose', POSE)]} for f in range(frames)]
        raw[..., :2] = np.round(raw[..., :2], 6)
        cases.append({'frames': browser, 'expected': to_features(raw).round(5).tolist()})
    (HERE.parent / 'tests' / 'word-features.fixture.json').write_text(json.dumps(cases))


if __name__ == '__main__':
    demo_clips()
    parity_fixture()
    print('Wrote models/demo-signs.json and tests/word-features.fixture.json')
