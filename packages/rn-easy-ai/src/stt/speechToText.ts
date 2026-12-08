import { OnDeviceAIError } from '../core/errors';
import { ModelManager, type DownloadProgress } from '../core/modelManager';
import { STT_MODELS, VAD_MODEL, type SttLanguage, type SttModelSpec } from '../core/models';
import { readWav, resample, type PcmAudio } from '../core/wav';
import { native } from '../native';
import type { SpeechRecognizer, SpeechSegment, VadConfig, VoiceActivityDetector } from '../specs/OnDeviceAI.nitro';
import { formatTranscript, joinTranscripts } from './text';

export type SttModelId = 'stt-zipformer-vi' | 'stt-zipformer-en';

/** The VAD and the models' features all run at 16 kHz. */
const SAMPLE_RATE = 16000;
/** Clips up to this long are transcribed in one pass; longer ones are split with the VAD. */
const MAX_SINGLE_PASS_SECONDS = 30;
/** How much audio is fed to the VAD at a time when splitting a file. */
const VAD_FEED_SAMPLES = SAMPLE_RATE * 10;

export interface LoadSttOptions {
  /** Overrides the default model for the language. */
  model?: SttModelId;
  onProgress?: (progress: DownloadProgress) => void;
  threads?: number;
}

export interface TranscriptSegment {
  text: string;
  /** Start and end of the utterance in the audio, in seconds. */
  start: number;
  end: number;
}

export interface Transcript {
  text: string;
  segments: TranscriptSegment[];
}

/** A WAV file URI, or decoded audio. */
export type SttInput = string | PcmAudio;

export interface SttSessionOptions {
  /** Called with each utterance as soon as it is transcribed. */
  onResult?: (segment: TranscriptSegment) => void;
  /** Called when feeding or transcribing fails. The error is also thrown by `stop()`. */
  onError?: (error: Error) => void;
  /** Silence, in seconds, that ends an utterance. Defaults to 0.5. */
  minSilenceDuration?: number;
  /** Speech probability above which audio counts as speech. Defaults to 0.5. */
  threshold?: number;
}

/**
 * Offline speech-to-text for Vietnamese and English (Zipformer).
 *
 * ```ts
 * const stt = await SpeechToText.load('vi');
 * const { text } = await stt.transcribe(recordingUri);
 * ```
 */
export class SpeechToText {
  static readonly models = STT_MODELS;
  readonly language: SttLanguage;
  readonly modelId: SttModelId;
  private readonly recognizer: SpeechRecognizer;
  private readonly vadPath: string;

  private constructor(model: SttModelSpec, recognizer: SpeechRecognizer, vadPath: string) {
    this.language = model.language;
    this.modelId = model.id as SttModelId;
    this.recognizer = recognizer;
    this.vadPath = vadPath;
  }

  static async load(language: SttLanguage = 'vi', options: LoadSttOptions = {}): Promise<SpeechToText> {
    const model = options.model
      ? STT_MODELS.find((m) => m.id === options.model)
      : STT_MODELS.find((m) => m.language === language);
    if (!model) {
      throw new OnDeviceAIError('model-not-found', `Unknown speech-to-text model "${options.model ?? language}".`);
    }
    // The VAD is tiny; download it alongside so live sessions and long files work offline.
    await ModelManager.ensure(VAD_MODEL.id);
    await ModelManager.ensure(model.id, { onProgress: options.onProgress });

    const dir = ModelManager.directory(model.id).replace(/\/$/, '');
    const recognizer = await native().createOfflineRecognizer({
      encoder: `${dir}/${model.encoder}`,
      decoder: `${dir}/${model.decoder}`,
      joiner: `${dir}/${model.joiner}`,
      tokens: `${dir}/tokens.txt`,
      threads: options.threads ?? 2,
    });
    return new SpeechToText(model, recognizer, ModelManager.path(VAD_MODEL.id, 'silero_vad.onnx'));
  }

  /** Transcribes a recording. Long recordings are split into utterances at pauses. */
  async transcribe(input: SttInput): Promise<Transcript> {
    const audio = typeof input === 'string' ? await readWav(input) : input;
    if (audio.samples.length === 0) throw new OnDeviceAIError('invalid-audio', 'Recording is empty.');

    const duration = audio.samples.length / audio.sampleRate;
    if (duration <= MAX_SINGLE_PASS_SECONDS) {
      // Native code resamples properly, so short clips go in at their own rate.
      const text = await this.recognize(audio.samples, audio.sampleRate);
      return { text, segments: text ? [{ text, start: 0, end: duration }] : [] };
    }

    const samples = resample(audio.samples, audio.sampleRate, SAMPLE_RATE);
    const vad = await this.createVad();
    try {
      const found: SpeechSegment[] = [];
      for (let i = 0; i < samples.length; i += VAD_FEED_SAMPLES) {
        const chunk = samples.slice(i, i + VAD_FEED_SAMPLES);
        found.push(...(await vad.accept(chunk.buffer)));
      }
      found.push(...(await vad.flush()));

      const segments: TranscriptSegment[] = [];
      for (const segment of found) {
        const result = await this.transcribeSegment(segment);
        if (result.text) segments.push(result);
      }
      return { text: joinTranscripts(segments.map((s) => s.text)), segments };
    } finally {
      vad.dispose();
    }
  }

  /**
   * Starts live transcription. Feed it microphone audio as it arrives; each utterance is
   * transcribed when the speaker pauses.
   *
   * ```ts
   * const session = await stt.createSession({ onResult: (s) => append(s.text) });
   * recorder.onData((pcm) => session.feed(pcm, 16000));
   * const { text } = await session.stop();
   * ```
   */
  async createSession(options: SttSessionOptions = {}): Promise<SttSession> {
    const vad = await this.createVad({
      minSilenceDuration: options.minSilenceDuration,
      threshold: options.threshold,
    });
    return new SttSession(vad, (segment) => this.transcribeSegment(segment), options);
  }

  dispose(): void {
    this.recognizer.dispose();
  }

  private async recognize(samples: Float32Array, sampleRate: number): Promise<string> {
    // Copy when the samples are a view into a larger buffer, which the native side would read whole.
    const exact =
      samples.byteOffset === 0 && samples.byteLength === samples.buffer.byteLength ? samples : samples.slice();
    const result = await this.recognizer.transcribe(exact.buffer as ArrayBuffer, sampleRate);
    return formatTranscript(result.text, this.language);
  }

  private async transcribeSegment(segment: SpeechSegment): Promise<TranscriptSegment> {
    const samples = new Float32Array(segment.samples);
    const text = await this.recognize(samples, SAMPLE_RATE);
    const start = segment.start / SAMPLE_RATE;
    return { text, start, end: start + samples.length / SAMPLE_RATE };
  }

  private createVad(config: Omit<VadConfig, 'model'> = {}): Promise<VoiceActivityDetector> {
    return native().createVad({ ...config, model: this.vadPath });
  }
}

/** A live transcription, created by {@linkcode SpeechToText.createSession}. */
export class SttSession {
  private readonly vad: VoiceActivityDetector;
  private readonly transcribeSegment: (segment: SpeechSegment) => Promise<TranscriptSegment>;
  private readonly options: SttSessionOptions;
  private readonly segments: TranscriptSegment[] = [];
  /** Feeds run one after another so utterances come out in order. */
  private queue: Promise<void> = Promise.resolve();
  private error: Error | undefined;
  private stopped = false;

  constructor(
    vad: VoiceActivityDetector,
    transcribeSegment: (segment: SpeechSegment) => Promise<TranscriptSegment>,
    options: SttSessionOptions,
  ) {
    this.vad = vad;
    this.transcribeSegment = transcribeSegment;
    this.options = options;
  }

  /** True while the speaker is talking. */
  get isSpeech(): boolean {
    return this.vad.isSpeech;
  }

  /** Mono samples in [-1, 1], at any sample rate (16 kHz avoids resampling). */
  feed(samples: Float32Array, sampleRate: number): Promise<void> {
    if (this.stopped) throw new OnDeviceAIError('invalid-audio', 'Session is stopped.');
    const chunk = resample(samples, sampleRate, SAMPLE_RATE).slice();
    return this.enqueue(async () => this.handle(await this.vad.accept(chunk.buffer)));
  }

  /** Transcribes what is left and returns the whole transcript. */
  async stop(): Promise<Transcript> {
    if (!this.stopped) {
      this.stopped = true;
      await this.enqueue(async () => this.handle(await this.vad.flush()));
      this.vad.dispose();
    }
    if (this.error) throw this.error;
    return { text: joinTranscripts(this.segments.map((s) => s.text)), segments: [...this.segments] };
  }

  private enqueue(task: () => Promise<void>): Promise<void> {
    this.queue = this.queue.then(task).catch((e: unknown) => {
      const error = e instanceof Error ? e : new Error(String(e));
      this.error ??= error;
      this.options.onError?.(error);
    });
    return this.queue;
  }

  private async handle(found: SpeechSegment[]): Promise<void> {
    for (const segment of found) {
      const result = await this.transcribeSegment(segment);
      if (!result.text) continue;
      this.segments.push(result);
      this.options.onResult?.(result);
    }
  }
}
