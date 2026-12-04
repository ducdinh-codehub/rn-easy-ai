import { native } from '../native';
import type { ExecutionProvider, MemoryInfo, OnnxSession, SessionOptions } from '../specs/OnDeviceAI.nitro';

/**
 * Loads an `.onnx` file into a session. Pass a local path or `file://` URI,
 * for example one returned by `ModelManager.ensure()`.
 */
export function loadOnnxModel(path: string, options: SessionOptions = {}): Promise<OnnxSession> {
  return native().createSession(path, options);
}

export interface RuntimeInfo {
  onnxRuntimeVersion: string;
  availableProviders: ExecutionProvider[];
}

export function runtimeInfo(): RuntimeInfo {
  const ai = native();
  return { onnxRuntimeVersion: ai.onnxRuntimeVersion, availableProviders: ai.availableProviders };
}

/** Device RAM and how much of it this app can still use. */
export function memoryInfo(): MemoryInfo {
  return native().memoryInfo();
}
