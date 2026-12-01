import { OnDeviceAIError } from '../core/errors';
import { ModelManager, type DownloadProgress } from '../core/modelManager';
import { SPEAKER_MODELS } from '../core/models';
import { readWav, type PcmAudio } from '../core/wav';
import { native } from '../native';
import type { SpeakerEmbedder } from '../specs/OnDeviceAI.nitro';

export type SpeakerModelId =
  | 'speaker-campplus-en'
  | 'speaker-campplus-zh-en'
  | 'speaker-eres2net-en'
  | 'speaker-resnet34-en'
  | 'speaker-titanet-small';

/** An enrolled speaker. Treat it as biometric data and keep it in secure storage. */
export interface Voiceprint {
  /** Voiceprints are only comparable with the model that made them. */
  modelId: string;
  vector: number[];
}

export interface VerifyResult {
  /** Cosine similarity in [-1, 1]. Higher means more likely the same speaker. */
  score: number;
  isMatch: boolean;
}

export interface LoadSpeakerOptions {
  onProgress?: (progress: DownloadProgress) => void;
  threads?: number;
  /** Overrides the model's default match threshold. */
  threshold?: number;
}

/** A WAV file URI, or decoded audio. */
export type AudioInput = string | PcmAudio;

/** All supported speaker models were trained on 16 kHz audio. */
const MODEL_SAMPLE_RATE = 16000;

/** Linear-interpolation resampler. Good enough for speaker embeddings, which ignore high frequencies. */
export function resample(samples: Float32Array, from: number, to: number): Float32Array {
  if (from === to) return samples;
  const out = new Float32Array(Math.floor((samples.length * to) / from));
  const step = from / to;
  for (let i = 0; i < out.length; i++) {
    const pos = i * step;
    const i0 = Math.floor(pos);
    const i1 = Math.min(i0 + 1, samples.length - 1);
    const t = pos - i0;
    out[i] = samples[i0]! * (1 - t) + samples[i1]! * t;
  }
  return out;
}

function normalize(v: ArrayLike<number>): number[] {
  let sum = 0;
  for (let i = 0; i < v.length; i++) sum += v[i]! * v[i]!;
  const norm = Math.sqrt(sum) || 1;
  return Array.from(v, (x) => x / norm);
}

export function cosineSimilarity(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i]! * b[i]!;
    na += a[i]! * a[i]!;
    nb += b[i]! * b[i]!;
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

/** Averages several embeddings into one L2-normalized vector. */
export function averageEmbeddings(embeddings: ArrayLike<number>[]): number[] {
  const first = embeddings[0];
  if (!first) throw new OnDeviceAIError('invalid-audio', 'Need at least one clip.');
  const sum = new Array<number>(first.length).fill(0);
  for (const e of embeddings) for (let i = 0; i < sum.length; i++) sum[i]! += e[i]!;
  return normalize(sum);
}

/**
 * Speaker verification: enroll a voice from a few clips, then check whether new
 * clips are the same person. Runs fully on device.
 *
 * ```ts
 * const verifier = await SpeakerVerifier.load('speaker-campplus-en');
 * const voiceprint = await verifier.enroll([clip1, clip2, clip3]);
 * const { isMatch, score } = await verifier.verify(newClip, voiceprint);
 * ```
 */
export class SpeakerVerifier {
  readonly modelId: string;
  readonly threshold: number;
  private readonly embedder: SpeakerEmbedder;

  private constructor(modelId: string, threshold: number, embedder: SpeakerEmbedder) {
    this.modelId = modelId;
    this.threshold = threshold;
    this.embedder = embedder;
  }

  static async load(
    modelId: SpeakerModelId = 'speaker-campplus-en',
    options: LoadSpeakerOptions = {},
  ): Promise<SpeakerVerifier> {
    const model = SPEAKER_MODELS.find((m) => m.id === modelId);
    if (!model) throw new OnDeviceAIError('model-not-found', `Unknown speaker model "${modelId}".`);
    const path = await ModelManager.ensure(modelId, { onProgress: options.onProgress });
    const embedder = await native().createSpeakerEmbedder(path, options.threads ?? 2);
    return new SpeakerVerifier(modelId, options.threshold ?? model.threshold, embedder);
  }

  /** L2-normalized embedding of one clip. */
  async embed(input: AudioInput): Promise<number[]> {
    const audio = typeof input === 'string' ? await readWav(input) : input;
    if (audio.samples.length === 0) throw new OnDeviceAIError('invalid-audio', 'Recording is empty.');
    const samples = resample(audio.samples, audio.sampleRate, MODEL_SAMPLE_RATE);
    const buffer = await this.embedder.embed(samples.slice().buffer as ArrayBuffer, MODEL_SAMPLE_RATE);
    const embedding = new Float32Array(buffer);
    if (!embedding.some((x) => x !== 0) || embedding.some((x) => !Number.isFinite(x))) {
      throw new OnDeviceAIError('invalid-audio', 'The speaker model returned an empty embedding for this clip.');
    }
    return normalize(embedding);
  }

  /** Builds a voiceprint from enrollment clips. 3 clips of about 4 seconds work well. */
  async enroll(clips: AudioInput[]): Promise<Voiceprint> {
    const embeddings: number[][] = [];
    for (const clip of clips) embeddings.push(await this.embed(clip));
    return { modelId: this.modelId, vector: averageEmbeddings(embeddings) };
  }

  async verify(clip: AudioInput, voiceprint: Voiceprint): Promise<VerifyResult> {
    if (voiceprint.modelId !== this.modelId) {
      throw new OnDeviceAIError(
        'invalid-audio',
        `Voiceprint was made with "${voiceprint.modelId}" but this verifier uses "${this.modelId}".`,
      );
    }
    const score = cosineSimilarity(await this.embed(clip), voiceprint.vector);
    return { score, isMatch: score >= this.threshold };
  }

  /** Frees the model's memory now. */
  dispose(): void {
    this.embedder.dispose();
  }
}
