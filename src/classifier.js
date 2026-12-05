// k-nearest-neighbours over feature vectors. Small, explainable, trains instantly in the browser.
export class Knn {
  constructor(k = 5, maxDistance = 1.2) {
    this.k = k;
    this.maxDistance = maxDistance;
    this.samples = [];
  }

  add(label, features) {
    this.samples.push({ label, features });
  }

  remove(label) {
    this.samples = this.samples.filter((s) => s.label !== label);
  }

  counts() {
    const out = {};
    for (const s of this.samples) out[s.label] = (out[s.label] ?? 0) + 1;
    return out;
  }

  predict(features) {
    const near = this.samples
      .map((s) => ({ label: s.label, d: Math.hypot(...s.features.map((v, i) => v - features[i])) }))
      .sort((a, b) => a.d - b.d)
      .slice(0, this.k);
    if (!near.length || near[0].d > this.maxDistance) return null;
    const votes = {};
    for (const n of near) votes[n.label] = (votes[n.label] ?? 0) + 1 / (n.d + 1e-6);
    const total = Object.values(votes).reduce((a, b) => a + b, 0);
    const [label, weight] = Object.entries(votes).sort((a, b) => b[1] - a[1])[0];
    return { label, confidence: weight / total };
  }

  toJSON() {
    return { version: 1, samples: this.samples };
  }

  load(json) {
    const ok = json?.version === 1 && Array.isArray(json.samples) && json.samples.every(
      (s) => typeof s.label === 'string' && Array.isArray(s.features) && s.features.length === 63 && s.features.every(Number.isFinite));
    if (!ok) throw new Error('Not a sample file from this app');
    this.samples = json.samples;
  }
}
