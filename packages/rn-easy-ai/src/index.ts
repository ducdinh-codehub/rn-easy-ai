// Core: model downloads and the shared ONNX Runtime.
export { ModelManager, type DownloadProgress, type EnsureOptions, type ModelManagerConfig } from './core/modelManager';
export { useModelDownload, type ModelDownload, type ModelDownloadStatus } from './core/useModelDownload';
export { BUILT_IN_MODELS, KOKORO_VI_VOICES, type ModelFile, type ModelSpec, type ModelTask } from './core/models';
export { OnDeviceAIError, type OnDeviceAIErrorCode } from './core/errors';
export { loadOnnxModel, memoryInfo, runtimeInfo, type RuntimeInfo } from './core/runtime';
export { tensor, asFloat32, asInt64, output, type TypedArray } from './core/tensor';
export { imageToTensor, pixelsToTensor, toImageCoords, type ImageTensorData } from './core/image';
export type {
  ExecutionProvider,
  ImageColor,
  ImageFit,
  ImageLayout,
  ImageTensorOptions,
  PixelFormat,
  PixelsInfo,
  MemoryInfo,
  NamedTensor,
  OnnxSession,
  SessionOptions,
  TensorInfo,
  TensorType,
} from './specs/OnDeviceAI.nitro';

// Features are also available as `rn-easy-ai/tts`, `/stt`, `/voice` and `/vision`. The on-device
// LLM is only available as `rn-easy-ai/llm`, so apps that don't use it never need llama.rn.
export * from './tts';
export * from './stt';
export * from './voice';
export * from './vision';
