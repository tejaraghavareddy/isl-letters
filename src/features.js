// Turns MediaPipe hand results into a fixed-size vector for the classifier.
// One 64-value block per hand slot: 63 normalized landmark values + 1 presence flag.
// Slot 0 is the hand MediaPipe labels "Left", slot 1 is "Right".

export const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

export const VECTOR_SIZE = 128;

function handVector(landmarks) {
  const wrist = landmarks[0];
  const wx = wrist.x;
  const wy = wrist.y;
  const wz = wrist.z ?? 0;

  const rel = new Float32Array(63);
  let maxDist = 1e-6;
  for (let i = 0; i < 21; i++) {
    const dx = landmarks[i].x - wx;
    const dy = landmarks[i].y - wy;
    const dz = (landmarks[i].z ?? 0) - wz;
    rel[i * 3] = dx;
    rel[i * 3 + 1] = dy;
    rel[i * 3 + 2] = dz;
    const d = Math.hypot(dx, dy, dz);
    if (d > maxDist) maxDist = d;
  }
  for (let i = 0; i < 63; i++) rel[i] /= maxDist;
  return rel;
}

function handednessLabel(result, handIndex) {
  const lists = result.handedness ?? result.handednesses ?? result.handHandednesses ?? [];
  const name = lists[handIndex]?.[0]?.categoryName;
  if (name === 'Left' || name === 'Right') return name;
  return handIndex === 0 ? 'Left' : 'Right';
}

export function extractFeatures(result) {
  const vector = new Float32Array(VECTOR_SIZE);
  const hands = result?.landmarks ?? [];
  for (let i = 0; i < hands.length; i++) {
    const slot = handednessLabel(result, i) === 'Right' ? 1 : 0;
    const block = slot * 64;
    const rel = handVector(hands[i]);
    vector.set(rel, block);
    vector[block + 63] = 1;
  }
  return vector;
}

export function handCountFrom(vector) {
  return (vector[63] > 0 ? 1 : 0) + (vector[127] > 0 ? 1 : 0);
}

// Root-mean-square distance between two feature vectors.
// 0 means the hand shape did not change. A bigger value means more motion.
export function featureDistance(a, b) {
  if (!a || !b || a.length !== b.length) return Infinity;
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return Math.sqrt(sum / a.length);
}
