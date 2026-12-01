import { Directory, File, Paths } from 'expo-file-system';

import { encodeWav } from '../core/wav';

// Join per-batch PCM waveforms (same sample rate, Float32) into one buffer, inserting a short
// silence between batches so consecutive sentences get a natural pause. Playing one combined
// buffer gives gapless, fluent playback — used for the cached/exported clip.
//
// For low-latency streaming we instead play each chunk as its own file the moment it's ready
// (see `appendSilence`): the seams land on sentence boundaries, exactly where `gapMs` of pause
// is natural anyway, so they're inaudible while playback starts after just the first chunk.

/** Return a copy of `chunk` with `gapMs` of trailing silence — the per-sentence pause, baked in. */
export function appendSilence(
  chunk: Float32Array,
  sampleRate: number,
  gapMs = 150,
): Float32Array {
  const gap = Math.max(0, Math.round((gapMs / 1000) * sampleRate));
  if (gap === 0) return chunk;
  const out = new Float32Array(chunk.length + gap); // tail is zero-filled → silence
  out.set(chunk, 0);
  return out;
}

/** Concatenate waveform chunks with `gapMs` of silence between each. */
export function concatWaveforms(
  chunks: Float32Array[],
  sampleRate: number,
  gapMs = 150,
): Float32Array {
  if (chunks.length === 0) return new Float32Array(0);
  if (chunks.length === 1) return chunks[0];

  const gap = Math.max(0, Math.round((gapMs / 1000) * sampleRate));
  const total = chunks.reduce((n, c) => n + c.length, 0) + gap * (chunks.length - 1);
  const out = new Float32Array(total); // zero-filled → the gaps are silence

  let offset = 0;
  chunks.forEach((c, i) => {
    out.set(c, offset);
    offset += c.length + (i < chunks.length - 1 ? gap : 0);
  });
  return out;
}

export interface SpeechAudio {
  /** Mono samples in [-1, 1]. */
  samples: Float32Array;
  sampleRate: number;
}

/** Writes audio to a WAV file in the cache folder and returns its `file://` URI, ready for expo-audio. */
export function saveWav(audio: SpeechAudio, fileName = `speech-${Date.now()}.wav`): string {
  const dir = new Directory(Paths.cache, 'ondevice-ai');
  dir.create({ intermediates: true, idempotent: true });
  const file = new File(dir, fileName);
  if (file.exists) file.delete();
  file.write(encodeWav(audio.samples, audio.sampleRate));
  return file.uri;
}
