// Hold-out accuracy for the bundled samples: node scripts/evaluate.js [file]
// Frames in one recording are near-duplicates, so the test set is the last block of each letter, not a random pick.
import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';
import { Knn } from '../src/classifier.js';

const file = process.argv[2] ?? new URL('../samples/sign-samples.json', import.meta.url);
const { samples } = JSON.parse(readFileSync(file, 'utf8'));
const byLabel = Map.groupBy(samples, (s) => s.label);

function score(train, test, k, maxDistance) {
  const knn = new Knn(k, maxDistance);
  knn.samples = train;
  const confusion = {};
  let right = 0;
  for (const s of test) {
    const got = knn.predict(s.features)?.label ?? '(none)';
    if (got === s.label) right++;
    else (confusion[s.label] ??= {})[got] = (confusion[s.label][got] ?? 0) + 1;
  }
  return { accuracy: right / test.length, confusion };
}

// 1. Same session: last 10 frames of every letter held out.
const train = [], test = [];
for (const list of byLabel.values()) { train.push(...list.slice(0, -10)); test.push(...list.slice(-10)); }
assert.equal(train.length + test.length, samples.length);

console.log(`Same-session hold-out: ${train.length} train, ${test.length} test, ${byLabel.size} letters\n`);
console.log('k  maxDistance  accuracy');
let best = null;
for (const k of [1, 3, 5, 9]) {
  for (const maxDistance of [0.3, 0.6, 1.2]) {
    const r = score(train, test, k, maxDistance);
    console.log(`${String(k).padEnd(3)}${String(maxDistance).padEnd(13)}${(r.accuracy * 100).toFixed(1)}%`);
    if (!best || r.accuracy > best.accuracy) best = { k, maxDistance, ...r };
  }
}
console.log(`\nBest k=${best.k} maxDistance=${best.maxDistance}. Mistakes (true -> predicted x count):`);
for (const [label, wrong] of Object.entries(best.confusion)) console.log(`  ${label} -> ${Object.entries(wrong).map(([g, n]) => `${g} x${n}`).join(', ')}`);

// 2. Cross session: letters recorded twice (80 frames) test the second recording against everything else's first.
const twice = [...byLabel].filter(([, list]) => list.length >= 80).map(([label]) => label);
if (twice.length) {
  const firstOnly = [...byLabel.values()].flatMap((list) => list.slice(0, 40));
  const second = twice.flatMap((label) => byLabel.get(label).slice(40));
  const r = score(firstOnly, second, best.k, best.maxDistance);
  console.log(`\nCross-session (${twice.join(', ')}: trained on recording 1, tested on recording 2): ${(r.accuracy * 100).toFixed(1)}%`);
  for (const [label, wrong] of Object.entries(r.confusion)) console.log(`  ${label} -> ${Object.entries(wrong).map(([g, n]) => `${g} x${n}`).join(', ')}`);
}
