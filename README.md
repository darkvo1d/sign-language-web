# Sign Letters in the Browser

Webcam hand tracking with MediaPipe Hand Landmarker and a k-nearest-neighbours classifier you
train yourself in seconds. Static site, no server, video never leaves the device.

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
