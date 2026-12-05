// Turns 21 MediaPipe hand landmarks into a vector that ignores position and size.
export function toFeatures(landmarks, handedness = 'Right') {
  if (!landmarks || landmarks.length !== 21) return null;
  const wrist = landmarks[0];
  const mirror = handedness === 'Left' ? -1 : 1; // fold both hands onto one shape
  const points = landmarks.map((p) => [(p.x - wrist.x) * mirror, p.y - wrist.y, (p.z ?? 0) - (wrist.z ?? 0)]);
  const scale = Math.max(...points.map((p) => Math.hypot(...p)));
  if (!scale) return null;
  return points.flatMap((p) => p.map((v) => v / scale));
}
