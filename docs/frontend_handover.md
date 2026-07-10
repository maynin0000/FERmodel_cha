# FER Frontend Handover

This document defines how the frontend should run the FER ONNX model in a browser/WebRTC flow.

## Runtime Pipeline

```text
camera frame
-> face detection / face mesh in JS
-> aligned face crop
-> resize to 64x64 RGB
-> normalize and convert to NCHW tensor
-> ONNX Runtime Web inference
-> softmax
-> EMA smoothing
-> threshold / hold policy
-> trigger policy
-> UI emotion
```

Face detection and crop should be implemented in the frontend, preferably with MediaPipe JS. The FER model assumes that the input is already a valid face crop.

## Model Files

Use the latest exported files from:

```text
outputs/fer_model.onnx
outputs/fer_model.onnx.data
```

If the exported ONNX uses external data, both files must be served from the same public path. Missing `.onnx.data` will make model loading fail.

## Model Input

```text
name: input
shape: [1, 3, 64, 64]
dtype: float32
layout: NCHW
color: RGB
range before normalization: 0.0 ~ 1.0
mean: [0.5, 0.5, 0.5]
std: [0.5, 0.5, 0.5]
```

Browser canvas data usually comes as RGBA:

```text
[R, G, B, A, R, G, B, A, ...]
```

The frontend must convert this to a channel-first `Float32Array`:

```text
[R channel..., G channel..., B channel...]
```

Example:

```ts
function canvasImageDataToNchw(imageData: ImageData): Float32Array {
  const { data, width, height } = imageData;
  if (width !== 64 || height !== 64) {
    throw new Error(`Expected 64x64 crop, got ${width}x${height}`);
  }

  const chw = new Float32Array(1 * 3 * 64 * 64);
  const plane = 64 * 64;

  for (let y = 0; y < 64; y += 1) {
    for (let x = 0; x < 64; x += 1) {
      const hwIndex = y * 64 + x;
      const rgbaIndex = hwIndex * 4;

      const r = data[rgbaIndex] / 255;
      const g = data[rgbaIndex + 1] / 255;
      const b = data[rgbaIndex + 2] / 255;

      chw[hwIndex] = (r - 0.5) / 0.5;
      chw[plane + hwIndex] = (g - 0.5) / 0.5;
      chw[2 * plane + hwIndex] = (b - 0.5) / 0.5;
    }
  }

  return chw;
}
```

## Model Output

```text
name: logits
shape: [1, 4]
dtype: float32
```

Class order:

```text
0: positive
1: neutral
2: surprise
3: negative
```

Apply softmax in JS:

```ts
function softmax(logits: Float32Array | number[]): number[] {
  const maxLogit = Math.max(...logits);
  const exps = Array.from(logits, (x) => Math.exp(x - maxLogit));
  const sum = exps.reduce((acc, x) => acc + x, 0);
  return exps.map((x) => x / sum);
}
```

## ONNX Runtime Web

Recommended package:

```text
onnxruntime-web
```

Recommended execution provider order:

```ts
const session = await ort.InferenceSession.create('/models/fer_model.onnx', {
  executionProviders: ['wasm', 'webgl'],
});
```

For this MobileNetV3-small FER model, WASM is usually stable enough for realtime use. WebGL or WebGPU can be tested later, but should be validated on target mobile browsers because backend behavior varies by device.

Memory warning:

```ts
const inputTensor = new ort.Tensor('float32', inputData, [1, 3, 64, 64]);
const results = await session.run({ input: inputTensor });
```

Do not keep creating tensors/results without releasing references. ONNX Runtime Web may hold backend memory longer than normal JS objects, especially with WebGL/WASM. After inference, drop references to tensors/results and dispose when the runtime object supports it.

```ts
// Depending on the ORT object/version, dispose may or may not exist.
(inputTensor as any).dispose?.();
Object.values(results).forEach((value: any) => value.dispose?.());
```

## Runtime Policy

Current baseline:

```text
ema_alpha: 0.45
unknown_threshold: 0.45
negative_threshold: 0.70
trigger_window: 15
trigger_min_hits: 5
trigger_min_confidence: 0.50
```

Policy rules:

```text
1. Compute softmax(logits).
2. Apply EMA to probability vector.
3. If top confidence < unknown_threshold, hold previous displayed emotion.
4. If top class is negative and negative confidence < negative_threshold, hold previous displayed emotion.
5. Otherwise, treat top class as candidate emotion.
6. Update displayed emotion only when candidate appears at least trigger_min_hits times in the latest trigger_window frames and mean confidence >= trigger_min_confidence.
```

Important: do not map weak negative to neutral. Hold the previous stable emotion instead. This prevents flickering.

TypeScript-style policy sketch:

```ts
const classNames = ['positive', 'neutral', 'surprise', 'negative'] as const;

function applyEma(prev: number[] | null, probs: number[], alpha: number): number[] {
  if (!prev) return probs;
  return probs.map((p, i) => alpha * p + (1 - alpha) * prev[i]);
}

function getCandidate(probs: number[]) {
  let predIndex = 0;
  for (let i = 1; i < probs.length; i += 1) {
    if (probs[i] > probs[predIndex]) predIndex = i;
  }

  const pred = classNames[predIndex];
  const conf = probs[predIndex];

  if (conf < 0.45) return { candidate: null, pred, conf, reason: 'hold:low_confidence' };
  if (pred === 'negative' && conf < 0.70) {
    return { candidate: null, pred, conf, reason: 'hold:weak_negative' };
  }
  return { candidate: pred, pred, conf, reason: 'accept' };
}
```

## Async / FPS Control

Do not run AI inference synchronously inside every `requestAnimationFrame` paint cycle. It can block UI rendering.

Recommended options:

```text
Option A: Run UI rendering at normal requestAnimationFrame speed, run inference at 10~15 FPS.
Option B: If inference is already running, skip the current frame and hold previous emotion.
Option C: Use a Web Worker for preprocessing/inference if UI jank appears.
```

Pseudo flow:

```ts
let inferenceRunning = false;
let lastDisplayedEmotion = 'unknown';

async function inferenceTick() {
  if (inferenceRunning) return;
  inferenceRunning = true;
  try {
    // crop face, preprocess, run ONNX, update policy
  } finally {
    inferenceRunning = false;
  }
}

setInterval(inferenceTick, 100); // 10 FPS inference

function renderLoop() {
  // draw video/UI using lastDisplayedEmotion
  requestAnimationFrame(renderLoop);
}
renderLoop();
```

## Face Crop Contract

The frontend detector should provide a face crop, not the full frame.

Recommended crop behavior:

```text
detector: MediaPipe FaceDetector / FaceMesh in JS
alignment: eye-based roll correction if landmarks are available
padding: 15~25% around face box
resize: 64x64
color: RGB
```

When no face is detected:

```text
Do not run FER on the full frame.
Do not force neutral.
Set state to no_face or hold previous stable emotion depending on UX.
```

## Debug Overlay

During integration, show these values:

```text
raw top class
smoothed top class + confidence
displayed emotion
policy reason
per-class probabilities
face detected / no_face
inference FPS
```

This makes threshold tuning much faster.

## Tuning Plan

Start with:

```text
unknown_threshold = 0.45
negative_threshold = 0.70
ema_alpha = 0.45
trigger_window = 15
trigger_min_hits = 5
trigger_min_confidence = 0.50
```

Tune in browser with real webcam conditions:

```text
If negative false positives are frequent: raise negative_threshold to 0.75~0.85.
If emotion changes feel too slow: raise ema_alpha or lower trigger_min_hits.
If UI flickers: lower ema_alpha or raise trigger_min_hits.
If too many unknown/hold states: lower unknown_threshold slightly.
```

## Ownership Boundary

AI side provides:

```text
FER ONNX model
input/output contract
class order
normalization
EMA / threshold / trigger policy
recommended default thresholds
```

Frontend side owns:

```text
browser camera/WebRTC
JS face detector / face crop
canvas preprocessing
ONNX Runtime Web integration
UI rendering and async scheduling
```
