import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { toWordFeatures, WordSegmenter } from '../src/word-features.js';

const cases = JSON.parse(readFileSync(new URL('./word-features.fixture.json', import.meta.url)));

test('browser features match training/features.py', () => {
  for (const { frames, expected } of cases) {
    const got = toWordFeatures(frames);
    const want = expected.flat();
    assert.equal(got.length, want.length);
    want.forEach((v, i) => assert.ok(Math.abs(got[i] - v) < 1e-3, `index ${i}: ${got[i]} vs ${v}`));
  }
});

test('no hands gives null', () => {
  assert.equal(toWordFeatures([{ left: null, right: null, pose: null }]), null);
});

test('segmenter emits a clip after the hands leave, and drops blips', () => {
  const seg = new WordSegmenter(3, 4);
  const hand = { right: [[0, 0]] };
  const none = {};
  assert.equal(seg.push(hand), null);
  assert.equal([none, none, none].map((f) => seg.push(f)).at(-1), null); // 1 frame: too short
  for (let i = 0; i < 5; i++) seg.push(hand);
  seg.push(none); seg.push(none);
  assert.equal(seg.push(none).length, 5);
});
