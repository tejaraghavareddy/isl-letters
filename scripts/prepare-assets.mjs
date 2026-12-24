// Copies the MediaPipe wasm files and downloads the hand model into public/.
// Run before dev or build. The files are not committed.
import { cp, mkdir, access } from 'node:fs/promises';
import { constants } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const wasmSrc = resolve(root, 'node_modules/@mediapipe/tasks-vision/wasm');
const wasmDst = resolve(root, 'public/mediapipe/wasm');
const modelDir = resolve(root, 'public/models');
const modelDst = resolve(modelDir, 'hand_landmarker.task');
const modelUrl =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

async function exists(path) {
  try {
    await access(path, constants.F_OK);
    return true;
  } catch {
    return false;
  }
}

await mkdir(dirname(wasmDst), { recursive: true });
await cp(wasmSrc, wasmDst, { recursive: true });

await mkdir(modelDir, { recursive: true });
if (!(await exists(modelDst))) {
  console.log('Downloading hand landmark model…');
  const res = await fetch(modelUrl);
  if (!res.ok) throw new Error(`Model download failed: ${res.status} ${res.statusText}`);
  const { writeFile } = await import('node:fs/promises');
  await writeFile(modelDst, Buffer.from(await res.arrayBuffer()));
  console.log('Model saved to public/models/hand_landmarker.task');
} else {
  console.log('Hand landmark model already present.');
}
