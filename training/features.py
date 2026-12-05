"""MediaPipe Holistic frames -> fixed-size model input. The browser must apply the same steps."""
import numpy as np

FRAMES = 32  # every clip is resampled to this many frames
LEFT = slice(468, 489)  # Kaggle asl-signs layout: face 0-467, left hand, pose 489-521, right hand
RIGHT = slice(522, 543)
POSE = 489 + np.array([0, 11, 12, 13, 14, 15, 16])  # nose, shoulders, elbows, wrists (left, right pairs)
POSE_SWAP = [0, 2, 1, 4, 3, 6, 5]  # left<->right when mirroring
POINTS = 21 + 21 + len(POSE)
FEATURES = POINTS * 2  # x, y per point


def to_features(frames):
    """frames: (F, 543, 3) float with NaN for missing points. Returns (FRAMES, FEATURES) float32, or None."""
    xy = np.asarray(frames, dtype=np.float32)[..., :2]
    left, right, pose = xy[:, LEFT], xy[:, RIGHT], xy[:, POSE]
    seen_left = ~np.isnan(left).all(axis=(1, 2))
    seen_right = ~np.isnan(right).all(axis=(1, 2))
    keep = seen_left | seen_right  # frames with no hand carry no sign
    if not keep.any():
        return None

    pts = np.concatenate([left, right, pose], axis=1)[keep]  # (F', 49, 2)
    shoulders = pts[:, 42 + 1:42 + 3]
    if np.isnan(shoulders).all():
        centre, scale = np.nanmean(pts, axis=(0, 1)), np.nanmax(np.nanstd(pts, axis=(0, 1)))
    else:
        centre = np.nanmean(shoulders, axis=(0, 1))
        scale = np.nanmean(np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=-1))
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    pts = (pts - centre) / scale

    if seen_left.sum() > seen_right.sum():  # left-handed signer: mirror so every clip looks right-handed
        pts[..., 0] *= -1
        pts = np.concatenate([pts[:, 21:42], pts[:, :21], pts[:, 42:][:, POSE_SWAP]], axis=1)

    pts = np.nan_to_num(pts, nan=0.0)
    idx = np.linspace(0, len(pts) - 1, FRAMES).round().astype(int)
    return pts[idx].reshape(FRAMES, FEATURES)
