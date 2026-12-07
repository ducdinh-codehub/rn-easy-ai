import type { HybridObject } from 'react-native-nitro-modules';

// The one native module of the library. Everything runs on a single ONNX Runtime
// (the copy that ships with sherpa-onnx), so general ONNX models, speaker embedding
// and Piper TTS never pull in a second `libonnxruntime`.
//
// Every object also has Nitro's built-in `dispose()`, which frees its native memory
// right away instead of waiting for garbage collection.

export type TensorType =
  | 'float32'
  | 'float16'
  | 'int64'
  | 'int32'
  | 'int8'
  | 'uint8'
  | 'bool';

/** Static description of a model input or output. Dynamic dimensions are `-1`. */
export interface TensorInfo {
  name: string;
  type: TensorType;
  shape: number[];
}

/** A tensor passed to or returned from {@linkcode OnnxSession.run}. */
export interface NamedTensor {
  name: string;
  type: TensorType;
  shape: number[];
  /** Raw little-endian element bytes, e.g. a `Float32Array`'s `.buffer`. */
  data: ArrayBuffer;
}

export type ExecutionProvider = 'cpu' | 'xnnpack' | 'coreml' | 'nnapi';

export interface SessionOptions {
  /** Intra-op threads. Defaults to 4; values below 2 are raised to 2. */
  threads?: number;
  /**
   * Providers to try in order. Unavailable ones are skipped, and the CPU provider
   * is always the final fallback. Defaults to CPU only.
   */
  providers?: ExecutionProvider[];
}

export interface OnnxSession
  extends HybridObject<{ ios: 'c++'; android: 'c++' }> {
  readonly inputs: TensorInfo[];
  readonly outputs: TensorInfo[];
  /** Runs on a background thread. */
  run(inputs: NamedTensor[]): Promise<NamedTensor[]>;
  /** Runs on the calling thread (e.g. inside a frame processor worklet). */
  runSync(inputs: NamedTensor[]): NamedTensor[];
}

export interface SpeakerEmbedder
  extends HybridObject<{ ios: 'c++'; android: 'c++' }> {
  readonly dim: number;
  /** Mono float32 samples in [-1, 1]. Returns a float32 embedding buffer. */
  embed(samples: ArrayBuffer, sampleRate: number): Promise<ArrayBuffer>;
  /** Reads a PCM WAV file and embeds it. */
  embedFile(wavPath: string): Promise<ArrayBuffer>;
}

export interface VitsTtsConfig {
  /** Path to the `.onnx` model. */
  model: string;
  /** Path to `tokens.txt`. */
  tokens: string;
  /** Path to `espeak-ng-data/` (Piper voices need it). */
  dataDir?: string;
  /** Path to a lexicon file (non-Piper VITS voices). */
  lexicon?: string;
  threads?: number;
}

export interface KokoroTtsConfig {
  /** Path to the `.onnx` model. */
  model: string;
  /** Path to `voices.bin`. */
  voices: string;
  /** Path to `tokens.txt`. */
  tokens: string;
  /** Path to `espeak-ng-data/`, used for words missing from the lexicon. */
  dataDir: string;
  /** Path to a lexicon file, e.g. `lexicon-us-en.txt`. */
  lexicon?: string;
  /** espeak-ng language, e.g. `en-us` or `en` (British). */
  lang?: string;
  threads?: number;
}

export interface GeneratedAudio {
  /** Mono float32 samples in [-1, 1]. */
  samples: ArrayBuffer;
  sampleRate: number;
}

export interface OfflineTts
  extends HybridObject<{ ios: 'c++'; android: 'c++' }> {
  readonly sampleRate: number;
  readonly numSpeakers: number;
  generate(text: string, speakerId: number, speed: number): Promise<GeneratedAudio>;
}

export type ImageFit = 'stretch' | 'contain';
export type ImageLayout = 'nchw' | 'nhwc';
export type ImageColor = 'rgb' | 'bgr' | 'gray';

export interface ImageTensorOptions {
  /** Output width. When only width or height is set, the other keeps the image's aspect ratio. */
  width?: number;
  height?: number;
  /**
   * `stretch` (default) fills the output and may distort the image. `contain` keeps the
   * aspect ratio and pads the borders with `padValue`.
   */
  fit?: ImageFit;
  /** `nchw` (default) gives shape `[1, C, H, W]`, `nhwc` gives `[1, H, W, C]`. */
  layout?: ImageLayout;
  /** Channel order. `gray` gives one channel. Defaults to `rgb`. */
  color?: ImageColor;
  /** Each value becomes `(pixel / 255 - mean) / std`. Pass 1 value or 1 per channel. */
  mean?: number[];
  std?: number[];
  /** Pixel value (0-255) for the borders added by `contain`. Defaults to 0 (black). */
  padValue?: number;
}

export interface ImageTensor {
  /** float32 values. */
  data: ArrayBuffer;
  shape: number[];
  /** Image size after applying its EXIF rotation, before resizing. */
  sourceWidth: number;
  sourceHeight: number;
  /** Maps image coordinates to tensor coordinates: `x * scaleX + offsetX`. */
  scaleX: number;
  scaleY: number;
  offsetX: number;
  offsetY: number;
}

/** Byte order of raw 8-bit pixels. iOS camera frames are usually `bgra`, Android `rgba`. */
export type PixelFormat = 'rgb' | 'rgba' | 'bgra';

/** Describes raw pixels in memory, e.g. a camera frame. */
export interface PixelsInfo {
  width: number;
  height: number;
  /** Bytes from one row to the next, including padding. Defaults to `width` x bytes per pixel. */
  bytesPerRow?: number;
  format: PixelFormat;
  /** Degrees (0, 90, 180 or 270) to rotate clockwise to make the image upright. Defaults to 0. */
  rotation?: number;
  /** Flip horizontally after rotating, e.g. for a front camera. */
  mirror?: boolean;
}

export interface MemoryInfo {
  /** Physical RAM of the device, in bytes. */
  totalBytes: number;
  /**
   * Memory this app can still use before the OS kills it, in bytes. iOS reports the
   * app's own limit; Android reports the system-wide `MemAvailable`.
   */
  availableBytes: number;
}

export interface OnDeviceAI
  extends HybridObject<{ ios: 'c++'; android: 'c++' }> {
  /** Version of the linked ONNX Runtime, e.g. `1.27.0`. */
  readonly onnxRuntimeVersion: string;
  /** Execution providers compiled into this ONNX Runtime build. */
  readonly availableProviders: ExecutionProvider[];
  memoryInfo(): MemoryInfo;
  /** Marks a file or folder as excluded from iCloud backup. No-op on Android. */
  excludeFromBackup(path: string): boolean;
  createSession(modelPath: string, options: SessionOptions): Promise<OnnxSession>;
  createSpeakerEmbedder(modelPath: string, threads: number): Promise<SpeakerEmbedder>;
  createVitsTts(config: VitsTtsConfig): Promise<OfflineTts>;
  createKokoroTts(config: KokoroTtsConfig): Promise<OfflineTts>;
  /** Decodes a JPEG, PNG or BMP file, applies its EXIF rotation, resizes and normalizes it. */
  imageToTensor(path: string, options: ImageTensorOptions): Promise<ImageTensor>;
  /**
   * Same as `imageToTensor`, for raw pixels already in memory (e.g. a camera frame).
   * Runs on the calling thread, so it can be used inside a frame processor.
   */
  pixelsToTensor(pixels: ArrayBuffer, info: PixelsInfo, options: ImageTensorOptions): ImageTensor;
}
