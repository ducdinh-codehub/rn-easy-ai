import { native } from '../native';
import type { ImageTensorOptions, PixelsInfo } from '../specs/OnDeviceAI.nitro';

export interface ImageTensorData {
  /** Pixel values, laid out as `shape` says. */
  data: Float32Array;
  /** `[1, C, H, W]` (`nchw`, the default) or `[1, H, W, C]` (`nhwc`). */
  shape: number[];
  /** Image size after applying its EXIF rotation, before resizing. */
  sourceWidth: number;
  sourceHeight: number;
  /** Maps image coordinates to tensor coordinates: `x * scaleX + offsetX`. */
  scaleX: number;
  scaleY: number;
  /** Size of the borders added by `fit: 'contain'`, in tensor pixels. */
  offsetX: number;
  offsetY: number;
}

/**
 * Prepares a photo for a vision model: decodes a JPEG, PNG or BMP file, turns it upright
 * using its EXIF orientation, resizes it, then normalizes each value to
 * `(pixel / 255 - mean) / std`. Runs on a background thread.
 *
 * Pass a local path or `file://` URI. Copy `content://` or `ph://` images (for example from
 * a photo picker) to a local file first.
 *
 * ```ts
 * const img = await imageToTensor(photoUri, { width: 640, height: 640 });
 * const [out] = await session.run([tensor('images', 'float32', img.data, img.shape)]);
 * ```
 */
export async function imageToTensor(path: string, options: ImageTensorOptions): Promise<ImageTensorData> {
  checkSize(options);
  const result = await native().imageToTensor(path, options);
  return { ...result, data: new Float32Array(result.data) };
}

/**
 * Same as {@linkcode imageToTensor}, for raw 8-bit pixels already in memory, such as a
 * camera frame. Runs synchronously on the calling thread and doesn't keep `pixels`.
 *
 * `info.rotation` is how far (0, 90, 180 or 270 degrees clockwise) the pixels must be
 * turned to be upright; `sourceWidth`/`sourceHeight` and `toImageCoords` then refer to the
 * upright image.
 *
 * ```ts
 * const img = pixelsToTensor(buffer, { width: 1280, height: 720, format: 'bgra', rotation: 90 },
 *   { width: 640, height: 640 });
 * ```
 */
export function pixelsToTensor(pixels: ArrayBuffer, info: PixelsInfo, options: ImageTensorOptions): ImageTensorData {
  checkSize(options);
  const result = native().pixelsToTensor(pixels, info, options);
  return { ...result, data: new Float32Array(result.data) };
}

function checkSize(options: ImageTensorOptions): void {
  for (const side of ['width', 'height'] as const) {
    const value = options[side];
    if (value !== undefined && !(Number.isInteger(value) && value > 0)) {
      throw new Error(`${side} must be a positive integer, got ${value}`);
    }
  }
}

/** Maps a point from tensor coordinates back to the original (upright) image. */
export function toImageCoords(img: ImageTensorData, x: number, y: number): { x: number; y: number } {
  return { x: (x - img.offsetX) / img.scaleX, y: (y - img.offsetY) / img.scaleY };
}
