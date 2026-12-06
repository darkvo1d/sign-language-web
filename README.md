# Sign Letters in the Browser

Webcam hand tracking with MediaPipe Hand Landmarker and a k-nearest-neighbours classifier you
train yourself in seconds. Static site, no server, video never leaves the device.

## Words (`words.html`)

Sign one ASL word at a time and it is added to the subtitles. A 1D CNN (inverted-residual blocks) reads
32 frames of MediaPipe hand and upper-body points and picks one of 250 everyday signs. It was trained
with PyTorch on a GPU from Google's [asl-signs](https://www.kaggle.com/competitions/asl-signs) Kaggle
data (21 signers) and runs in the page with onnxruntime-web. Training code: [training/](training/).

- 78.8% top-1 on 3 signers held out from training entirely.
- Training randomly stretches width and height and shifts timing. Without that, a landscape-vs-portrait
  camera stretch cut held-out accuracy from 78.5% to about 59%; with it, accuracy stays at about 78%.
- The first model scored about 60% in an informal live test by the author, in poor lighting. In the
  author's live test the current model did better; that has not been measured yet.
- Recognises single signs, not ASL grammar: the output is a list of words, not an English sentence.

## Starter letters

On first visit the page loads `samples/sign-samples.json`: 24 still ASL letters (A–Y without J and Z)
recorded by the author, so it works without training. Once you record or import your own, those are
kept in your browser and used instead.

## Run

```bash
npm run serve   # then open http://localhost:8000
npm test        # Node 22+, no install needed
npm run evaluate   # hold-out accuracy for samples/sign-samples.json (or pass another export)
```

## Measured accuracy

`npm run evaluate` on the starter letters (1,040 frames, 24 letters). The last 10 frames of each
letter are held out as a block, since neighbouring frames of one recording are near-duplicates.

| k | maxDistance | accuracy |
|---|---|---|
| 1 | 0.6 | 95.4% |
| 5 (app default) | 1.2 (app default) | 92.5% |
| 9 | 0.6 | 90.0% |

Most mistakes at the best setting: T ↔ U (8 of 240) and X → W (3).

These are same-session numbers, so they are optimistic: test frames come from the same recording,
person and lighting as the training frames. A fair cross-session figure needs a second recording of
every letter.

**Known data issue.** T and W were each recorded twice. The second T take matches U, not T, and the
second W take does not match the first W. Testing those second takes against everything else gives
2.5%, which reflects the labels, not the classifier. They cause the T/U and X/W confusions above and
are due to be removed or re-recorded.

## Deploy

Pushes to `main` publish through GitHub Pages (Settings → Pages → Source: GitHub Actions).

## Limits

Recognises the still hand poses you record. It is not a sign language translator, and its
accuracy depends on your samples. This is separate from the earlier video-based ASL model,
whose accuracy figures do not apply here.
