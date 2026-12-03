export type OnDeviceAIErrorCode =
  | 'model-not-found'
  | 'download-failed'
  | 'size-mismatch'
  | 'checksum-mismatch'
  | 'not-downloaded'
  | 'invalid-audio'
  | 'input-too-long';

export class OnDeviceAIError extends Error {
  readonly code: OnDeviceAIErrorCode;

  constructor(code: OnDeviceAIErrorCode, message: string) {
    super(message);
    this.name = 'OnDeviceAIError';
    this.code = code;
  }
}
