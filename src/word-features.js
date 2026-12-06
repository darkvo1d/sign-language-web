// Browser twin of training/features.py: per-frame landmarks -> the 32 x 98 input the word model was trained on.
// Frame: { left, right, pose } where each is an array of [x, y] (21, 21, 7 points) or null.
// pose = nose, left shoulder, right shoulder, left elbow, right elbow, left wrist, right wrist.
export const FRAMES = 32;
const POSE_SWAP = [0, 2, 1, 4, 3, 6, 5];
const nanPoints = (n) => Array.from({ length: n }, () => [NaN, NaN]);

function nanMean(values) {
  const ok = values.filter(Number.isFinite);
  return ok.length ? ok.reduce((a, b) => a + b, 0) / ok.length : NaN;
}

function nanStd(values) {
  const ok = values.filter(Number.isFinite);
  const m = nanMean(ok);
  return Math.sqrt(nanMean(ok.map((v) => (v - m) ** 2)));
}

export function toWordFeatures(frames) {
  const kept = frames.filter((f) => f.left || f.right);
  if (!kept.length) return null;
  const seenLeft = kept.filter((f) => f.left).length;
  const seenRight = kept.filter((f) => f.right).length;
  let pts = kept.map((f) => [...(f.left ?? nanPoints(21)), ...(f.right ?? nanPoints(21)), ...(f.pose ?? nanPoints(7))]);

  const shoulders = pts.flatMap((p) => [p[43], p[44]]);
  let centre, scale;
  if (shoulders.every(([x, y]) => Number.isNaN(x) && Number.isNaN(y))) {
    const all = pts.flat();
    centre = [0, 1].map((a) => nanMean(all.map((p) => p[a])));
    scale = Math.max(...[0, 1].map((a) => nanStd(all.map((p) => p[a]))));
  } else {
    centre = [0, 1].map((a) => nanMean(shoulders.map((p) => p[a])));
    scale = nanMean(pts.map((p) => Math.hypot(p[43][0] - p[44][0], p[43][1] - p[44][1])));
  }
  if (!Number.isFinite(scale) || scale < 1e-6) scale = 1;
  pts = pts.map((p) => p.map(([x, y]) => [(x - centre[0]) / scale, (y - centre[1]) / scale]));

  if (seenLeft > seenRight) { // left-handed signer: mirror so every clip looks right-handed
    pts = pts.map((p) => {
      const m = p.map(([x, y]) => [-x, y]);
      return [...m.slice(21, 42), ...m.slice(0, 21), ...POSE_SWAP.map((i) => m[42 + i])];
    });
  }

  const out = new Float32Array(FRAMES * pts[0].length * 2);
  for (let t = 0; t < FRAMES; t++) {
    const frame = pts[Math.round((t * (pts.length - 1)) / (FRAMES - 1))];
    frame.forEach(([x, y], i) => {
      out[(t * frame.length + i) * 2] = Number.isNaN(x) ? 0 : x;
      out[(t * frame.length + i) * 2 + 1] = Number.isNaN(y) ? 0 : y;
    });
  }
  return out;
}

// Splits the stream into one clip per sign: a clip ends once the hands have been out of view for `gap` frames.
export class WordSegmenter {
  constructor(gap = 8, minFrames = 8, maxFrames = 90) {
    Object.assign(this, { gap, minFrames, maxFrames, frames: [], missing: 0 });
  }

  push(frame) {
    const hands = Boolean(frame.left || frame.right);
    if (hands) { this.frames.push(frame); this.missing = 0; } else this.missing++;
    const done = (this.frames.length && this.missing >= this.gap) || this.frames.length >= this.maxFrames;
    if (!done) return null;
    const clip = this.frames;
    this.frames = [];
    return clip.length >= this.minFrames ? clip : null;
  }
}
