import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';

// Loads the MediaPipe hand tracker from local files in public/.
// It tries the GPU first and falls back to the CPU if needed.
export async function createHandLandmarker(baseUrl) {
  const fileset = await FilesetResolver.forVisionTasks(`${baseUrl}mediapipe/wasm`);
  const buildOptions = (delegate) => ({
    baseOptions: {
      modelAssetPath: `${baseUrl}models/hand_landmarker.task`,
      delegate,
    },
    runningMode: 'VIDEO',
    numHands: 2,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });

  try {
    return await HandLandmarker.createFromOptions(fileset, buildOptions('GPU'));
  } catch (err) {
    console.warn('GPU delegate failed, using CPU.', err);
    return await HandLandmarker.createFromOptions(fileset, buildOptions('CPU'));
  }
}
