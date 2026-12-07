import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({
  ensure: vi.fn(),
  loadOnnxModel: vi.fn(),
  imageToTensor: vi.fn(),
  pixelsToTensor: vi.fn(),
  run: vi.fn(),
  runSync: vi.fn(),
  dispose: vi.fn(),
}));
vi.mock('../core/modelManager', () => ({ ModelManager: { ensure: mocks.ensure } }));
vi.mock('../core/runtime', () => ({ loadOnnxModel: mocks.loadOnnxModel }));
vi.mock('react-native', () => ({
  Platform: { OS: 'ios' },
  StyleSheet: { create: <T>(s: T) => s },
  Text: 'Text',
  View: 'View',
}));
vi.mock('react-native-nitro-modules', () => ({ callback: (f: unknown) => ({ f }), getHostComponent: vi.fn() }));
vi.mock('../core/image', () => ({ imageToTensor: mocks.imageToTensor, pixelsToTensor: mocks.pixelsToTensor }));

const { ObjectDetector, parseDetections, COCO_LABELS } = await import('../vision');
const { OBJECT_DETECTION_CAMERA_VIEW_CONFIG } = await import('../vision/ObjectDetectionCamera');
const { BUILT_IN_MODELS } = await import('../core/models');

// Three raw detections as D-FINE returns them: labels, xyxy boxes in photo pixels, scores.
const raw = {
  labels: [15n, 65n, 0n],
  boxes: [10, 20, 110, 220, -5, 300, 50, 330, 600, 0, 700, 50],
  scores: [0.95, 0.6, 0.3],
};

describe('parseDetections', () => {
  it('keeps scores above the threshold, as x/y/width/height boxes', () => {
    expect(parseDetections(raw, 640, 480, COCO_LABELS)).toEqual([
      { label: 'cat', labelId: 15, score: 0.95, box: { x: 10, y: 20, width: 100, height: 200 } },
      // Clamped to the photo: x1 was -5.
      { label: 'remote', labelId: 65, score: 0.6, box: { x: 0, y: 300, width: 50, height: 30 } },
    ]);
  });

  it('applies threshold, labels and maxResults', () => {
    expect(parseDetections(raw, 640, 480, COCO_LABELS, { threshold: 0.2 }).map((d) => d.label)).toEqual([
      'cat',
      'remote',
      'person',
    ]);
    expect(parseDetections(raw, 640, 480, COCO_LABELS, { labels: ['remote'] }).map((d) => d.label)).toEqual([
      'remote',
    ]);
    expect(parseDetections(raw, 640, 480, COCO_LABELS, { maxResults: 1 })).toHaveLength(1);
  });

  it('drops boxes that are empty once clamped to the photo', () => {
    // The person box (x 600-700) lies fully outside a 500 px wide photo.
    expect(parseDetections(raw, 500, 480, COCO_LABELS, { threshold: 0 }).map((d) => d.label)).toEqual([
      'cat',
      'remote',
    ]);
  });

  it('sorts by score and names unknown classes', () => {
    const twoBoxes = { labels: [90, 1], boxes: [0, 0, 10, 10, 0, 0, 10, 10], scores: [0.7, 0.9] };
    const out = parseDetections(twoBoxes, 100, 100, COCO_LABELS);
    expect(out.map((d) => d.label)).toEqual(['bicycle', 'class 90']);
  });
});

describe('ObjectDetector', () => {
  beforeEach(() => {
    Object.values(mocks).forEach((m) => m.mockReset());
    mocks.ensure.mockResolvedValue('file:///models/dfine-n-coco/model.onnx');
    mocks.loadOnnxModel.mockResolvedValue({ run: mocks.run, runSync: mocks.runSync, dispose: mocks.dispose });
    const img = { data: new Float32Array(3 * 640 * 640), shape: [1, 3, 640, 640], sourceWidth: 640, sourceHeight: 480 };
    mocks.imageToTensor.mockResolvedValue(img);
    mocks.pixelsToTensor.mockReturnValue(img);
    const f32 = (a: number[]) => new Float32Array(a).buffer;
    const outputs = [
      { name: 'labels', type: 'int64', shape: [1, 3], data: BigInt64Array.from(raw.labels).buffer },
      { name: 'boxes', type: 'float32', shape: [1, 3, 4], data: f32(raw.boxes) },
      { name: 'scores', type: 'float32', shape: [1, 3], data: f32(raw.scores) },
    ];
    mocks.run.mockResolvedValue(outputs);
    mocks.runSync.mockReturnValue(outputs);
  });

  it('is in the model catalog', () => {
    const model = BUILT_IN_MODELS.find((m) => m.id === 'dfine-n-coco');
    expect(model?.task).toBe('object-detection');
    expect(model?.files[0]?.md5).toMatch(/^[0-9a-f]{32}$/);
  });

  it('downloads the model, then runs it on a 640x640 image with the photo size', async () => {
    const detector = await ObjectDetector.load('dfine-n-coco', { providers: ['coreml'] });
    expect(mocks.ensure).toHaveBeenCalledWith('dfine-n-coco', { onProgress: undefined });
    expect(mocks.loadOnnxModel).toHaveBeenCalledWith('file:///models/dfine-n-coco/model.onnx', {
      threads: undefined,
      providers: ['coreml'],
    });

    const objects = await detector.detect('file:///photo.jpg');
    expect(mocks.imageToTensor).toHaveBeenCalledWith('file:///photo.jpg', { width: 640, height: 640 });
    const [images, sizes] = mocks.run.mock.calls[0]![0];
    expect(images).toMatchObject({ name: 'images', type: 'float32', shape: [1, 3, 640, 640] });
    expect(sizes).toMatchObject({ name: 'orig_target_sizes', type: 'int64', shape: [1, 2] });
    expect(Array.from(new BigInt64Array(sizes.data))).toEqual([640n, 480n]);
    expect(objects.map((o) => [o.label, Number(o.score.toFixed(2))])).toEqual([
      ['cat', 0.95],
      ['remote', 0.6],
    ]);
  });

  it('detects in raw pixels synchronously with runSync', async () => {
    const detector = await ObjectDetector.load();
    const pixels = new ArrayBuffer(8);
    const info = { width: 720, height: 1280, format: 'bgra' as const, rotation: 90 };
    const objects = detector.detectPixels(pixels, info, { labels: ['cat'] });
    expect(mocks.pixelsToTensor).toHaveBeenCalledWith(pixels, info, { width: 640, height: 640 });
    expect(mocks.run).not.toHaveBeenCalled();
    const [, sizes] = mocks.runSync.mock.calls[0]![0];
    expect(Array.from(new BigInt64Array(sizes.data))).toEqual([640n, 480n]);
    expect(objects.map((o) => o.label)).toEqual(['cat']);
  });

  it('rejects unknown models and use after dispose', async () => {
    await expect(ObjectDetector.load('nope' as never)).rejects.toThrow('Unknown detection model');
    const detector = await ObjectDetector.load();
    detector.dispose();
    expect(mocks.dispose).toHaveBeenCalled();
    await expect(detector.detect('file:///photo.jpg')).rejects.toThrow('disposed');
    expect(() => detector.detectPixels(new ArrayBuffer(4), { width: 1, height: 1, format: 'rgba' })).toThrow('disposed');
  });
});

describe('ObjectDetectionCamera', () => {
  it('has the same view config as nitrogen generated', () => {
    const generated = JSON.parse(
      readFileSync(join(__dirname, '../../nitrogen/generated/shared/json/ObjectDetectionCameraConfig.json'), 'utf8'),
    );
    expect(OBJECT_DETECTION_CAMERA_VIEW_CONFIG).toEqual(generated);
  });
});
