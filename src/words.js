import { FilesetResolver, HandLandmarker, PoseLandmarker } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs';
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs';
import { FRAMES, toWordFeatures, WordSegmenter } from './word-features.js';

const WASM = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm';
const HAND_MODEL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const POSE_MODEL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';
const POSE_POINTS = [0, 11, 12, 13, 14, 15, 16]; // nose, shoulders, elbows, wrists
const MIN_CONFIDENCE = 0.3; // below this the word is shown as a guess but not added to the subtitles
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';

const $ = (id) => document.getElementById(id);
const video = $('video');
const canvas = $('overlay');
const meta = await (await fetch('./models/word-signs.json')).json();
const words = [];
let session = null;

$('all-signs').textContent = [...meta.signs].sort().join(', ');

// MediaPipe's hand labels assume a mirrored image, so hands are matched to the pose's wrists instead,
// the way MediaPipe Holistic (which made the training data) assigns them.
function toFrame(hands, pose) {
  const frame = { left: null, right: null, pose: pose ? POSE_POINTS.map((i) => [pose[i].x, pose[i].y]) : null };
  const pts = (h) => h.map((p) => [p.x, p.y]);
  if (!hands.length) return frame;
  if (!pose) { // shortcut: no body in view, fall back to the (mirrored) handedness label
    hands.forEach((h) => { frame[h.label === 'Left' ? 'right' : 'left'] = pts(h.points); });
    return frame;
  }
  const dist = (h, w) => Math.hypot(h.points[0].x - pose[w].x, h.points[0].y - pose[w].y);
  if (hands.length === 1) {
    frame[dist(hands[0], 15) < dist(hands[0], 16) ? 'left' : 'right'] = pts(hands[0].points);
  } else {
    const [a, b] = hands;
    const aIsLeft = dist(a, 15) + dist(b, 16) < dist(a, 16) + dist(b, 15);
    frame.left = pts((aIsLeft ? a : b).points);
    frame.right = pts((aIsLeft ? b : a).points);
  }
  return frame;
}

async function classify(clip) {
  const input = toWordFeatures(clip);
  const { logits } = await session.run({ landmarks: new ort.Tensor('float32', input, [1, FRAMES, input.length / FRAMES]) });
  const max = Math.max(...logits.data);
  const exp = Array.from(logits.data, (v) => Math.exp(v - max));
  const total = exp.reduce((a, b) => a + b, 0);
  return exp.map((v, i) => ({ sign: meta.signs[i], p: v / total })).sort((a, b) => b.p - a.p).slice(0, 3);
}

function showTop(top) {
  $('guess').textContent = top[0].sign;
  $('top').replaceChildren(...top.map(({ sign, p }) => {
    const li = document.createElement('li');
    li.textContent = `${sign} ${Math.round(p * 100)}%`;
    return li;
  }));
}

// Lets the signer tell a tracking miss (red) from a model miss (green, but wrong word).
function showTracking(id, name, ok) {
  const el = $(id);
  if (el.dataset.ok === String(ok)) return;
  el.dataset.ok = ok;
  el.textContent = `${name} ${ok ? '✓' : '✗'}`;
}

function drawLive(frame) {
  const ctx = canvas.getContext('2d');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  ctx.fillStyle = '#ff7a3d';
  for (const p of [...(frame.left ?? []), ...(frame.right ?? []), ...(frame.pose ?? [])]) {
    ctx.beginPath();
    ctx.arc(p[0] * canvas.width, p[1] * canvas.height, 4, 0, Math.PI * 2);
    ctx.fill();
  }
}

async function createDetectors(files) {
  const make = (delegate) => Promise.all([
    HandLandmarker.createFromOptions(files, { baseOptions: { modelAssetPath: HAND_MODEL, delegate }, runningMode: 'VIDEO', numHands: 2 }),
    PoseLandmarker.createFromOptions(files, { baseOptions: { modelAssetPath: POSE_MODEL, delegate }, runningMode: 'VIDEO', numPoses: 1 }),
  ]);
  try { return await make('GPU'); } catch { return make('CPU'); }
}

function run(handDetector, poseDetector) {
  const segmenter = new WordSegmenter();
  let lastTime = -1;
  let busy = false;
  const step = async () => {
    if (video.currentTime !== lastTime && video.videoWidth && !busy) {
      lastTime = video.currentTime;
      const now = performance.now();
      const handResult = handDetector.detectForVideo(video, now);
      const pose = poseDetector.detectForVideo(video, now).landmarks?.[0];
      const hands = (handResult.landmarks ?? []).map((points, i) => ({ points, label: handResult.handedness[i][0].categoryName }));
      const frame = toFrame(hands, pose);
      drawLive(frame);
      showTracking('t-hands', 'Hands', Boolean(frame.left || frame.right));
      showTracking('t-body', 'Shoulders', Boolean(pose && pose[11].visibility > 0.5 && pose[12].visibility > 0.5));
      const clip = segmenter.push(frame);
      busy = true;
      try {
        if (clip) {
          const top = await classify(clip);
          showTop(top);
          if (top[0].p >= MIN_CONFIDENCE) {
            words.push(top[0].sign);
            $('subtitles').textContent = words.slice(-8).join(' ').toUpperCase();
            $('status').textContent = 'Got it. Sign the next word.';
          } else {
            $('status').textContent = 'Not sure what that was. Try again, a little slower.';
          }
        } else if (segmenter.frames.length >= 8 && segmenter.frames.length % 6 === 0) {
          showTop(await classify(segmenter.frames)); // live guess while signing
          $('status').textContent = 'Signingâ€¦ drop your hands when done.';
        }
      } finally {
        busy = false;
      }
    }
    requestAnimationFrame(step);
  };
  step();
}

$('start').onclick = async () => {
  $('start').disabled = true;
  try {
    $('status').textContent = 'Loading hand, body and word modelsâ€¦';
    const files = await FilesetResolver.forVisionTasks(WASM);
    const [[hands, pose], loaded] = await Promise.all([createDetectors(files), ort.InferenceSession.create('./models/word-signs.onnx')]);
    session = loaded;
    video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    await video.play();
    $('status').textContent = 'Sit back so your shoulders are in view. Sign a word, then drop your hands.';
    run(hands, pose);
  } catch (error) {
    $('status').textContent = `Could not start: ${error.message}`;
    $('start').disabled = false;
  }
};

$('clear').onclick = () => { words.length = 0; $('subtitles').textContent = ''; };

// Demo replays: 49 points per frame, centred on the shoulders and scaled by shoulder width.
const HAND_BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];
const BODY_BONES = [[1, 2], [1, 3], [3, 5], [2, 4], [4, 6]].map(([a, b]) => [42 + a, 42 + b]);
const BONES = [...HAND_BONES, ...HAND_BONES.map(([a, b]) => [a + 21, b + 21]), ...BODY_BONES];

function drawDemo(ctx, points) {
  const { width: w, height: h } = ctx.canvas;
  const at = ([x, y]) => [w / 2 + x * w * 0.45, h * 0.45 + y * w * 0.45]; // 1 shoulder width = 45% of the card
  const seen = ([x, y]) => x !== 0 || y !== 0;
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = '#ff7a3d';
  ctx.lineWidth = 2.5;
  for (const [a, b] of BONES) {
    if (!seen(points[a]) || !seen(points[b])) continue;
    ctx.beginPath();
    ctx.moveTo(...at(points[a]));
    ctx.lineTo(...at(points[b]));
    ctx.stroke();
  }
  if (seen(points[42])) { // head
    ctx.beginPath();
    ctx.arc(...at(points[42]), w * 0.1, 0, Math.PI * 2);
    ctx.stroke();
  }
}

const demos = await (await fetch('./models/demo-signs.json')).json();
$('demos').replaceChildren(...Object.entries(demos).map(([sign, clip]) => {
  const button = document.createElement('button');
  const view = document.createElement('canvas');
  view.width = 180;
  view.height = 180;
  button.append(view, sign);
  button.setAttribute('aria-label', `Replay the sign for ${sign}`);
  const ctx = view.getContext('2d');
  drawDemo(ctx, clip[Math.floor(clip.length / 2)]);
  button.onclick = () => {
    let i = 0; // plays only when clicked, so it is shown even with reduced motion on
    const timer = setInterval(() => {
      drawDemo(ctx, clip[i++]);
      if (i === clip.length) clearInterval(timer);
    }, 70);
  };
  return button;
}));
