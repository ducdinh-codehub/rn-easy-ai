// Core: model downloads and the shared ONNX Runtime.
export { ModelManager, type DownloadProgress, type EnsureOptions, type ModelManagerConfig } from './core/modelManager';
export { BUILT_IN_MODELS, KOKORO_VI_VOICES, type ModelFile, type ModelSpec, type ModelTask } from './core/models';
export { OnDeviceAIError, type OnDeviceAIErrorCode } from './core/errors';
export { loadOnnxModel, runtimeInfo, type RuntimeInfo } from './core/runtime';
export { tensor, asFloat32, asInt64, output, type TypedArray } from './core/tensor';
export type {
  ExecutionProvider,
  NamedTensor,
  OnnxSession,
  SessionOptions,
  TensorInfo,
  TensorType,
} from './specs/OnDeviceAI.nitro';

// Features are also available as `rn-easy-ai/tts` and `/voice`.
export * from './tts';
export * from './voice';
