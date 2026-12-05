import { FilesetResolver, HandLandmarker } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs';
import { toFeatures } from './features.js';
import { Knn } from './classifier.js';
import { Subtitles } from './subtitles.js';

const WASM = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const KEY = 'sign-samples-v1';

const $ = (id) => document.getElementById(id);
const video = $('video');
const canvas = $('overlay');
const knn = new Knn();
const subtitles = new Subtitles();
let current = null;
let recording = null;

try {
  knn.load(JSON.parse(localStorage.getItem(KEY)));
} catch {
  // nothing saved yet: start from the bundled letters so visitors can try it without training
  try { knn.load(await (await fetch('./samples/sign-samples.json')).json()); } catch { /* start empty */ }
}

function save() {
  try { localStorage.setItem(KEY, JSON.stringify(knn)); } catch { /* storage unavailable */ }
}

function renderLabels() {
  $('labels').replaceChildren(...Object.entries(knn.counts()).sort().map(([label, n]) => {
    const item = document.createElement('li');
    const button = document.createElement('button');
    button.textContent = '×';
    button.setAttribute('aria-label', `Delete ${label}`);
    button.onclick = () => { knn.remove(label); save(); renderLabels(); };
    item.append(`${label} · ${n} `, button);
    return item;
  }));
}

function draw(landmarks) {
  const ctx = canvas.getContext('2d');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  ctx.fillStyle = '#ff7a3d';
  for (const p of landmarks ?? []) {
    ctx.beginPath();
    ctx.arc(p.x * canvas.width, p.y * canvas.height, 5, 0, Math.PI * 2);
    ctx.fill();
  }
}

function step(detector, lastTime = -1) {
  if (video.currentTime !== lastTime && video.videoWidth) {
    lastTime = video.currentTime;
    const result = detector.detectForVideo(video, performance.now());
    const hand = result.landmarks?.[0];
    current = hand ? toFeatures(hand, result.handedness?.[0]?.[0]?.categoryName) : null;
    draw(hand);
    if (recording && current) {
      knn.add(recording.label, current);
      if (--recording.left === 0) { recording = null; save(); $('status').textContent = 'Saved.'; }
      renderLabels();
    }
    const guess = current && !recording ? knn.predict(current) : null;
    $('guess').textContent = guess ? guess.label : '–';
    $('confidence').textContent = guess ? `${Math.round(guess.confidence * 100)}% of neighbour vote` : '';
    if (!recording) $('subtitles').textContent = subtitles.push(guess?.label ?? null);
  }
  requestAnimationFrame(() => step(detector, lastTime));
}

$('start').onclick = async () => {
  $('start').disabled = true;
  try {
    $('status').textContent = 'Loading hand model…';
    const files = await FilesetResolver.forVisionTasks(WASM);
    const detector = await HandLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: MODEL }, runningMode: 'VIDEO', numHands: 1,
    });
    video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    await video.play();
    $('record').disabled = false;
    $('status').textContent = 'Show one hand. Type a letter, then record it.';
    step(detector);
  } catch (error) {
    $('status').textContent = `Could not start: ${error.message}`;
    $('start').disabled = false;
  }
};

$('record').onclick = () => {
  const label = $('label').value.trim().toUpperCase();
  if (!label) { $('status').textContent = 'Type a label first.'; return; }
  recording = { label, left: 40 };
  $('status').textContent = `Recording ${label}. Move your hand slightly.`;
};

$('clear').onclick = () => { subtitles.clear(); $('subtitles').textContent = ''; };

$('export').onclick = () => {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([JSON.stringify(knn)], { type: 'application/json' }));
  link.download = 'sign-samples.json';
  link.click();
  URL.revokeObjectURL(link.href);
};

$('import').onchange = async (event) => {
  try {
    knn.load(JSON.parse(await event.target.files[0].text()));
    save(); renderLabels(); $('status').textContent = 'Samples imported.';
  } catch (error) {
    $('status').textContent = error.message;
  }
};

renderLabels();
