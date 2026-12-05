// Turns a noisy per-frame guess into typed text: a letter is written once it holds steady,
// and a space once the hand has been gone for a while.
export class Subtitles {
  constructor(hold = 15, gap = 20, maxLength = 80) {
    this.hold = hold; // frames a guess must stay the same (~0.5 s at 30 fps)
    this.gap = gap; // frames with no guess before a space
    this.maxLength = maxLength;
    this.text = '';
    this.last = null;
    this.run = 0;
    this.written = false;
  }

  push(label) {
    if (label === this.last) this.run++;
    else { this.last = label; this.run = 1; this.written = false; }
    if (this.written) return this.text;
    if (label && this.run >= this.hold) this.write(label);
    else if (!label && this.run >= this.gap && this.text && !this.text.endsWith(' ')) this.write(' ');
    return this.text;
  }

  write(chunk) {
    this.text = (this.text + chunk).slice(-this.maxLength);
    this.written = true;
  }

  clear() {
    this.text = '';
  }
}
