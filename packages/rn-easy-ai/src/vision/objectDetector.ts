import { OnDeviceAIError } from '../core/errors';
import { imageToTensor, pixelsToTensor, type ImageTensorData } from '../core/image';
import { ModelManager, type DownloadProgress } from '../core/modelManager';
import { DETECTION_MODELS, type DetectionModelSpec } from '../core/models';
import { loadOnnxModel } from '../core/runtime';
import { asFloat32, asInt64, output, tensor } from '../core/tensor';
import type { ExecutionProvider, NamedTensor, OnnxSession, PixelsInfo } from '../specs/OnDeviceAI.nitro';
import { COCO_LABELS } from './labels';

export type DetectionModelId = 'dfine-n-coco';

/** A box in photo pixels, from the top-left corner of the upright photo. */
export interface Box {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface Detection {
  /** Class name, e.g. `person` or `cat`. */
  label: string;
  /** Class index, 0-79 for COCO models. */
  labelId: number;
  /** Confidence, 0-1. */
  score: number;
  box: Box;
}

export interface LoadDetectorOptions {
  onProgress?: (progress: DownloadProgress) => void;
  threads?: number;
  /** Execution providers to try, e.g. `['coreml']` or `['nnapi']`. Defaults to CPU. */
  providers?: ExecutionProvider[];
}

export interface DetectOptions {
  /** Minimum score to keep. Defaults to 0.5. */
  threshold?: number;
  /** Keep at most this many detections, highest scores first. */
  maxResults?: number;
  /** Keep only these classes, e.g. `['person', 'car']`. */
  labels?: string[];
}

/** Raw outputs of a D-FINE-style detector: top-K labels, xyxy boxes in photo pixels, scores. */
export interface RawDetections {
  labels: ArrayLike<bigint | number>;
  /** `x1, y1, x2, y2` for each detection, flattened. */
  boxes: ArrayLike<number>;
  scores: ArrayLike<number>;
}

const DEFAULT_THRESHOLD = 0.5;

/**
 * Turns raw model outputs into detections: drops low scores and unwanted classes, clamps
 * boxes to the photo, and sorts by score.
 */
export function parseDetections(
  raw: RawDetections,
  imageWidth: number,
  imageHeight: number,
  names: readonly string[],
  options: DetectOptions = {},
): Detection[] {
  const threshold = options.threshold ?? DEFAULT_THRESHOLD;
  const wanted = options.labels ? new Set(options.labels) : undefined;
  const clamp = (v: number, max: number) => Math.min(Math.max(v, 0), max);
  const results: Detection[] = [];
  for (let i = 0; i < raw.scores.length; i++) {
    const score = raw.scores[i]!;
    if (!(score >= threshold)) continue;
    const labelId = Number(raw.labels[i]!);
    const label = names[labelId] ?? `class ${labelId}`;
    if (wanted && !wanted.has(label)) continue;
    const x1 = clamp(raw.boxes[i * 4]!, imageWidth);
    const y1 = clamp(raw.boxes[i * 4 + 1]!, imageHeight);
    const x2 = clamp(raw.boxes[i * 4 + 2]!, imageWidth);
    const y2 = clamp(raw.boxes[i * 4 + 3]!, imageHeight);
    if (x2 <= x1 || y2 <= y1) continue;
    results.push({ label, labelId, score, box: { x: x1, y: y1, width: x2 - x1, height: y2 - y1 } });
  }
  results.sort((a, b) => b.score - a.score);
  return options.maxResults !== undefined ? results.slice(0, options.maxResults) : results;
}

/**
 * Finds objects in photos: people, cars, animals, food and 70+ other everyday things.
 * Runs fully on device.
 *
 * ```ts
 * const detector = await ObjectDetector.load('dfine-n-coco');
 * const objects = await detector.detect(photoUri);
 * // [{ label: 'cat', score: 0.95, box: { x: 12, y: 50, width: 300, height: 410 } }, ...]
 * detector.dispose();
 * ```
 */
export class ObjectDetector {
  readonly modelId: DetectionModelId;
  /** Class names the model can find. */
  readonly labels: readonly string[];
  private readonly model: DetectionModelSpec;
  private session: OnnxSession | undefined;

  private constructor(modelId: DetectionModelId, model: DetectionModelSpec, session: OnnxSession) {
    this.modelId = modelId;
    this.model = model;
    this.labels = COCO_LABELS;
    this.session = session;
  }

  /** Downloads the model the first time (16 MB for `dfine-n-coco`), then loads it. */
  static async load(
    modelId: DetectionModelId = 'dfine-n-coco',
    options: LoadDetectorOptions = {},
  ): Promise<ObjectDetector> {
    const model = DETECTION_MODELS.find((m) => m.id === modelId);
    if (!model) throw new OnDeviceAIError('model-not-found', `Unknown detection model "${modelId}".`);
    const path = await ModelManager.ensure(modelId, { onProgress: options.onProgress });
    const session = await loadOnnxModel(path, { threads: options.threads, providers: options.providers });
    return new ObjectDetector(modelId, model, session);
  }

  /**
   * Finds objects in a JPEG, PNG or BMP file. Pass a local path or `file://` URI. Boxes are
   * in pixels of the upright photo (after its EXIF rotation).
   */
  async detect(imagePath: string, options: DetectOptions = {}): Promise<Detection[]> {
    const session = this.open();
    const size = this.model.inputSize;
    const img = await imageToTensor(imagePath, { width: size, height: size });
    return this.parse(await session.run(this.inputs(img)), img, options);
  }

  /**
   * Finds objects in raw pixels, such as a camera frame, on the calling thread. Boxes are in
   * pixels of the upright image (after `info.rotation`).
   *
   * ```ts
   * const objects = detector.detectPixels(buffer, { width: 1280, height: 720, format: 'bgra', rotation: 90 });
   * ```
   */
  detectPixels(pixels: ArrayBuffer, info: PixelsInfo, options: DetectOptions = {}): Detection[] {
    const session = this.open();
    const size = this.model.inputSize;
    const img = pixelsToTensor(pixels, info, { width: size, height: size });
    return this.parse(session.runSync(this.inputs(img)), img, options);
  }

  private open(): OnnxSession {
    if (!this.session) throw new Error('ObjectDetector was disposed.');
    return this.session;
  }

  /** The model's inputs: the 640x640 image and the upright size to scale boxes to. */
  private inputs(img: ImageTensorData): NamedTensor[] {
    return [
      tensor('images', 'float32', img.data, img.shape),
      tensor('orig_target_sizes', 'int64', BigInt64Array.of(BigInt(img.sourceWidth), BigInt(img.sourceHeight)), [1, 2]),
    ];
  }

  private parse(outputs: NamedTensor[], img: ImageTensorData, options: DetectOptions): Detection[] {
    const raw = {
      labels: asInt64(output(outputs, 'labels')),
      boxes: asFloat32(output(outputs, 'boxes')),
      scores: asFloat32(output(outputs, 'scores')),
    };
    return parseDetections(raw, img.sourceWidth, img.sourceHeight, this.labels, options);
  }

  /** Frees the model's memory. The detector can't be used afterwards. */
  dispose(): void {
    this.session?.dispose();
    this.session = undefined;
  }
}
