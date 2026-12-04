import { OnDeviceAIError } from '../core/errors';
import { ModelManager, type DownloadProgress } from '../core/modelManager';
import type { Gender } from '../core/models';
import { native } from '../native';
import type { OfflineTts } from '../specs/OnDeviceAI.nitro';
import { concatWaveforms, type SpeechAudio } from './audio';
import { chunkEnglish } from './text/chunk.en';
import { substituteWholeWords } from './text/substitute';

const MODEL_ID = 'kokoro-en';

// Speaker ids in Kokoro v1.0's voices.bin. Ids 0-27 are the English voices: the first letter
// is the accent (a = American, b = British), the second the gender.
const VOICE_IDS = [
  'af_alloy', 'af_aoede', 'af_bella', 'af_heart', 'af_jessica', 'af_kore', 'af_nicole', 'af_nova',
  'af_river', 'af_sarah', 'af_sky', 'am_adam', 'am_echo', 'am_eric', 'am_fenrir', 'am_liam',
  'am_michael', 'am_onyx', 'am_puck', 'am_santa', 'bf_alice', 'bf_emma', 'bf_isabella', 'bf_lily',
  'bm_daniel', 'bm_fable', 'bm_george', 'bm_lewis',
] as const;

export type KokoroEnVoiceId = (typeof VOICE_IDS)[number];
export type EnglishAccent = 'us' | 'gb';

export interface KokoroEnVoice {
  id: KokoroEnVoiceId;
  label: string;
  gender: Gender;
  accent: EnglishAccent;
  speakerId: number;
}

export const KOKORO_EN_VOICES: KokoroEnVoice[] = VOICE_IDS.map((id, speakerId) => ({
  id,
  label: id.charAt(3).toUpperCase() + id.slice(4),
  gender: id[1] === 'f' ? 'female' : 'male',
  accent: id[0] === 'a' ? 'us' : 'gb',
  speakerId,
}));

const ACCENTS: Record<EnglishAccent, { lexicon: string; lang: string }> = {
  us: { lexicon: 'lexicon-us-en.txt', lang: 'en-us' },
  gb: { lexicon: 'lexicon-gb-en.txt', lang: 'en' },
};

export interface LoadKokoroEnOptions {
  /** Pronunciation: `us` (default) or `gb`. Pick voices with the same accent for the best result. */
  accent?: EnglishAccent;
  onProgress?: (progress: DownloadProgress) => void;
  threads?: number;
}

export interface SpeakEnglishOptions {
  /** Defaults to `af_heart` (US) or `bf_emma` (British). */
  voice?: KokoroEnVoiceId;
  /** 1 is normal speed. */
  speed?: number;
  /** Whole-word replacements applied first, e.g. `[['rn-easy-ai', 'R N easy A I']]`. */
  substitutions?: [string, string][];
  /** Silence between sentence batches, in ms. */
  sentenceGapMs?: number;
  /** Called with each sentence batch as soon as it is ready, for low-latency playback. */
  onChunk?: (chunk: SpeechAudio, index: number, total: number) => void;
}

/**
 * English text-to-speech with Kokoro, American or British.
 *
 * ```ts
 * const tts = await KokoroEnglish.load({ onProgress: (p) => setProgress(p.fraction) });
 * const audio = await tts.synthesize('Hello from your phone!', { voice: 'af_heart' });
 * player.replace(saveWav(audio));
 * ```
 */
export class KokoroEnglish {
  static readonly voices = KOKORO_EN_VOICES;
  readonly accent: EnglishAccent;
  private readonly tts: OfflineTts;

  private constructor(tts: OfflineTts, accent: EnglishAccent) {
    this.tts = tts;
    this.accent = accent;
  }

  get sampleRate(): number {
    return this.tts.sampleRate;
  }

  static async load(options: LoadKokoroEnOptions = {}): Promise<KokoroEnglish> {
    const accent = options.accent ?? 'us';
    await ModelManager.ensure(MODEL_ID, { onProgress: options.onProgress });
    const dir = ModelManager.directory(MODEL_ID).replace(/\/$/, '');
    const tts = await native().createKokoroTts({
      model: `${dir}/model.int8.onnx`,
      voices: `${dir}/voices.bin`,
      tokens: `${dir}/tokens.txt`,
      dataDir: `${dir}/espeak-ng-data`,
      lexicon: `${dir}/${ACCENTS[accent].lexicon}`,
      lang: ACCENTS[accent].lang,
      threads: options.threads ?? 2,
    });
    return new KokoroEnglish(tts, accent);
  }

  /** Synthesizes any length of English text, split at sentence boundaries. */
  async synthesize(text: string, options: SpeakEnglishOptions = {}): Promise<SpeechAudio> {
    const voiceId = options.voice ?? (this.accent === 'gb' ? 'bf_emma' : 'af_heart');
    const voice = KOKORO_EN_VOICES.find((v) => v.id === voiceId);
    if (!voice) throw new OnDeviceAIError('model-not-found', `Unknown Kokoro English voice "${voiceId}".`);

    const prepared = options.substitutions ? substituteWholeWords(text, options.substitutions) : text;
    const batches = chunkEnglish(prepared);
    const sampleRate = this.tts.sampleRate;
    const chunks: Float32Array[] = [];
    for (let i = 0; i < batches.length; i++) {
      const audio = await this.tts.generate(batches[i]!, voice.speakerId, options.speed ?? 1);
      const samples = new Float32Array(audio.samples);
      chunks.push(samples);
      options.onChunk?.({ samples, sampleRate }, i, batches.length);
    }
    return { samples: concatWaveforms(chunks, sampleRate, options.sentenceGapMs), sampleRate };
  }

  dispose(): void {
    this.tts.dispose();
  }
}
