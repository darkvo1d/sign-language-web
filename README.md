# Sign Letters in the Browser

Webcam hand tracking with MediaPipe Hand Landmarker and a k-nearest-neighbours classifier you
train yourself in seconds. Static site, no server, video never leaves the device.

## Starter letters

On first visit the page loads `samples/sign-samples.json`: 24 still ASL letters (A–Y without J and Z)
recorded by the author, so it works without training. Once you record or import your own, those are
kept in your browser and used instead.

## Run

```bash
npm run serve   # then open http://localhost:8000
npm test        # Node 22+, no install needed
```

## Deploy

Pushes to `main` publish through GitHub Pages (Settings → Pages → Source: GitHub Actions).

## Limits

Recognises the still hand poses you record. It is not a sign language translator, and its
accuracy depends on your samples. This is separate from the earlier video-based ASL model,
whose accuracy figures do not apply here.
