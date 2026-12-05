import test from 'node:test';
import assert from 'node:assert/strict';
import { toFeatures } from '../src/features.js';
import { Knn } from '../src/classifier.js';
import { Subtitles } from '../src/subtitles.js';

const hand = (spread, dx = 0, size = 1) =>
  Array.from({ length: 21 }, (_, i) => ({ x: dx + size * i * 0.01, y: size * (i % 5) * spread, z: 0 }));
const close = (a, b) => a.every((v, i) => Math.abs(v - b[i]) < 1e-9);

test('features ignore position and size', () => {
  assert.ok(close(toFeatures(hand(0.02)), toFeatures(hand(0.02, 0.4, 2.5))));
});

test('mirrored left hand matches the right hand', () => {
  const left = hand(0.02).map((p) => ({ ...p, x: -p.x }));
  assert.ok(close(toFeatures(left, 'Left'), toFeatures(hand(0.02), 'Right')));
});

test('bad input gives null', () => {
  assert.equal(toFeatures([]), null);
});

test('classifier separates two shapes and survives export', () => {
  const knn = new Knn(3);
  for (let i = 0; i < 5; i++) {
    knn.add('A', toFeatures(hand(0.001 + i * 1e-4)));
    knn.add('B', toFeatures(hand(0.06 + i * 1e-4)));
  }
  assert.equal(knn.predict(toFeatures(hand(0.0012))).label, 'A');
  const copy = new Knn(3);
  copy.load(JSON.parse(JSON.stringify(knn)));
  assert.equal(copy.predict(toFeatures(hand(0.061))).label, 'B');
});

test('subtitles write steady letters once and a space after the hand leaves', () => {
  const subs = new Subtitles(3, 2);
  const feed = (label, n) => { for (let i = 0; i < n; i++) subs.push(label); };
  feed('H', 2); feed('X', 1); // flicker too short to count
  assert.equal(subs.text, '');
  feed('H', 10); // held long: written only once
  feed('I', 3); feed(null, 5); feed(null, 5);
  feed('O', 3);
  assert.equal(subs.text, 'HI O');
});

test('rejects foreign files and unknown shapes', () => {
  assert.throws(() => new Knn().load({ hello: 1 }));
  assert.equal(new Knn().predict(toFeatures(hand(0.02))), null);
});
