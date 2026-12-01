import { File } from 'expo-file-system';

import { OnDeviceAIError } from '../core/errors';
import { ModelManager, type DownloadProgress } from '../core/modelManager';
import { KOKORO_VI_VOICES } from '../core/models';
import { asFloat32, output, tensor } from '../core/tensor';
import { loadOnnxModel } from '../core/runtime';
import type { ExecutionProvider, OnnxSession } from '../specs/OnDeviceAI.nitro';
import { concatWaveforms, type SpeechAudio } from './audio';
import { chunkVietnamese } from './text/chunk';
import { substituteWholeWords } from './text/substitute';
import { MAX_TOKENS, phonemesToIds, SAMPLE_RATE } from './text/vocab';

const VOICE_ROWS = 510;
const STYLE_DIM = 256;

export type KokoroViModelId = 'kokoro-vi' | 'kokoro-vi-lite';
export type KokoroViVoiceId = (typeof KOKORO_VI_VOICES)[number]['id'];

export interface LoadKokoroOptions {
  /** `kokoro-vi-lite` (92 MB, default) or `kokoro-vi` (326 MB, best quality). */
  model?: KokoroViModelId;
  onProgress?: (progress: DownloadProgress) => void;
  threads?: number;
  /** Defaults to CPU, the setup verified on iOS and Android. CoreML and NNAPI are usually slower for Kokoro. */
  providers?: ExecutionProvider[];
}

export interface SpeakOptions {
  voice: KokoroViVoiceId;
  /** 1 is normal speed. */
  speed?: number;
  /** Whole-word replacements applied before phonemizing, e.g. `[['TPHCM', 'thành phố Hồ Chí Minh']]`. */
  substitutions?: [string, string][];
  /** Silence between sentences, in ms. */
  sentenceGapMs?: number;
  /** Called with each sentence batch as soon as it is ready, for low-latency playback. */
  onChunk?: (chunk: SpeechAudio, index: number, total: number) => void;
}

/**
 * Vietnamese text-to-speech with Kokoro.
 *
 * ```ts
 * const tts = await KokoroVietnamese.load({ onProgress: (p) => setProgress(p.fraction) });
 * const audio = await tts.synthesize('Xin chào Việt Nam', { voice: 'mai_linh' });
 * player.replace(saveWav(audio));
 * ```
 */
export class KokoroVietnamese {
  static readonly voices = KOKORO_VI_VOICES;
  readonly sampleRate = SAMPLE_RATE;
  private readonly session: OnnxSession;
  private readonly voicepacks = new Map<string, Float32Array>();

  private constructor(session: OnnxSession) {
    this.session = session;
  }

  static async load(options: LoadKokoroOptions = {}): Promise<KokoroVietnamese> {
    const path = await ModelManager.ensure(options.model ?? 'kokoro-vi-lite', { onProgress: options.onProgress });
    const session = await loadOnnxModel(path, {
      threads: options.threads ?? 4,
      providers: options.providers ?? ['cpu'],
    });
    return new KokoroVietnamese(session);
  }

  /** Downloads a voice ahead of time (each is about 0.5 MB). */
  async prepareVoice(voice: KokoroViVoiceId): Promise<void> {
    await this.voicepack(voice);
  }

  private async voicepack(voice: string): Promise<Float32Array> {
    const cached = this.voicepacks.get(voice);
    if (cached) return cached;
    if (!KOKORO_VI_VOICES.some((v) => v.id === voice)) {
      throw new OnDeviceAIError('model-not-found', `Unknown Kokoro voice "${voice}".`);
    }
    const uri = await ModelManager.ensure(`kokoro-vi-voice-${voice}`);
    const raw = await new File(uri).bytes();
    // Copy into an aligned buffer before viewing it as float32.
    const aligned = new Uint8Array(raw.length);
    aligned.set(raw);
    const pack = new Float32Array(aligned.buffer);
    this.voicepacks.set(voice, pack);
    return pack;
  }

  /** Synthesizes one phoneme batch (at most ~510 phonemes). */
  async synthesizePhonemes(phonemes: string, voice: KokoroViVoiceId, speed = 1): Promise<Float32Array> {
    const trimmed = phonemes.trim();
    const ids = phonemesToIds(trimmed);
    if (ids.length > MAX_TOKENS) {
      throw new OnDeviceAIError('input-too-long', `${ids.length} tokens is over the ${MAX_TOKENS} limit.`);
    }
    const pack = await this.voicepack(voice);
    const row = Math.min(Math.max([...trimmed].length, 1), VOICE_ROWS) - 1;
    const style = pack.slice(row * STYLE_DIM, (row + 1) * STYLE_DIM);

    const outputs = await this.session.run([
      tensor('input_ids', 'int64', BigInt64Array.from(ids, (v) => BigInt(v)), [1, ids.length]),
      tensor('ref_s', 'float32', style, [1, STYLE_DIM]),
      tensor('speed', 'float32', Float32Array.of(speed), []),
    ]);
    return asFloat32(output(outputs, 'waveform'));
  }

  /** Synthesizes any length of Vietnamese text, split at sentence boundaries. */
  async synthesize(text: string, options: SpeakOptions): Promise<SpeechAudio> {
    const prepared = options.substitutions ? substituteWholeWords(text, options.substitutions) : text;
    const batches = chunkVietnamese(prepared);
    const chunks: Float32Array[] = [];
    for (let i = 0; i < batches.length; i++) {
      const samples = await this.synthesizePhonemes(batches[i]!, options.voice, options.speed);
      chunks.push(samples);
      options.onChunk?.({ samples, sampleRate: SAMPLE_RATE }, i, batches.length);
    }
    return { samples: concatWaveforms(chunks, SAMPLE_RATE, options.sentenceGapMs), sampleRate: SAMPLE_RATE };
  }

  dispose(): void {
    this.session.dispose();
  }
}
