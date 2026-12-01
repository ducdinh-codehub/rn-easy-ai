import type { NamedTensor, TensorType } from '../specs/OnDeviceAI.nitro';

export type TypedArray =
  | Float32Array
  | BigInt64Array
  | Int32Array
  | Int8Array
  | Uint8Array
  | Uint16Array;

/**
 * Builds a {@linkcode NamedTensor} from a typed array. Copies only when the array is a
 * view into a larger buffer.
 */
export function tensor(name: string, type: TensorType, data: TypedArray, shape: number[]): NamedTensor {
  const whole = data.byteOffset === 0 && data.byteLength === data.buffer.byteLength;
  const buffer = whole ? data.buffer : data.slice().buffer;
  return { name, type, shape, data: buffer as ArrayBuffer };
}

/** Views an output tensor's bytes as a Float32Array. */
export function asFloat32(t: NamedTensor): Float32Array {
  if (t.type !== 'float32') throw new Error(`Tensor "${t.name}" is ${t.type}, not float32`);
  return new Float32Array(t.data);
}

/** Views an output tensor's bytes as a BigInt64Array. */
export function asInt64(t: NamedTensor): BigInt64Array {
  if (t.type !== 'int64') throw new Error(`Tensor "${t.name}" is ${t.type}, not int64`);
  return new BigInt64Array(t.data);
}

/** Finds an output by name, or throws a readable error listing what the model returned. */
export function output(outputs: NamedTensor[], name: string): NamedTensor {
  const found = outputs.find((o) => o.name === name);
  if (!found) {
    throw new Error(`Model has no output "${name}". Outputs: ${outputs.map((o) => o.name).join(', ')}`);
  }
  return found;
}
