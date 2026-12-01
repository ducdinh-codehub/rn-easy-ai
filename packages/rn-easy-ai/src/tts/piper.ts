import { Directory } from 'expo-file-system';

import { OnDeviceAIError } from '../core/errors';
import { native } from '../native';
import type { OfflineTts } from '../specs/OnDeviceAI.nitro';
import type { SpeechAudio } from './audio';

export interface LoadPiperOptions {
  /**
   * Folder of an extracted sherpa-onnx Piper voice: `<name>.onnx`, `tokens.txt` and
   * `espeak-ng-data/`. For example `vits-piper-vi_VN-vais1000-medium`.
   */
  dir: string;
  threads?: number;
}

/** Piper (VITS) text-to-speech via sherpa-onnx. */
export class PiperVoice {
  private readonly tts: OfflineTts;

  private constructor(tts: OfflineTts) {
    this.tts = tts;
  }

  get sampleRate(): number {
    return this.tts.sampleRate;
  }

  static async load({ dir, threads = 2 }: LoadPiperOptions): Promise<PiperVoice> {
    const folder = new Directory(dir);
    const names = folder.exists ? folder.list().map((e) => e.name) : [];
    const model = names.find((n) => n.endsWith('.onnx'));
    if (!model || !names.includes('tokens.txt')) {
      throw new OnDeviceAIError('not-downloaded', `No Piper voice (.onnx + tokens.txt) in ${dir}`);
    }
    const base = folder.uri.replace(/\/$/, '');
    const tts = await native().createVitsTts({
      model: `${base}/${model}`,
      tokens: `${base}/tokens.txt`,
      dataDir: names.includes('espeak-ng-data') ? `${base}/espeak-ng-data` : undefined,
      threads,
    });
    return new PiperVoice(tts);
  }

  async synthesize(text: string, { speed = 1, speakerId = 0 } = {}): Promise<SpeechAudio> {
    const audio = await this.tts.generate(text, speakerId, speed);
    return { samples: new Float32Array(audio.samples), sampleRate: audio.sampleRate };
  }

  dispose(): void {
    this.tts.dispose();
  }
}
