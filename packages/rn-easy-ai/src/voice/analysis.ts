import type { PcmAudio } from '../core/wav';

export type Tone = 'Deep' | 'Medium' | 'High';
export type Intonation = 'Monotone' | 'Natural' | 'Expressive';

export type VoiceAnalysis = {
  /** Median fundamental frequency of voiced speech, in Hz. */
  pitchHz: number;
  tone: Tone;
  /** Spread between the 10th and 90th percentile pitch, in semitones. */
  pitchRangeSemitones: number;
  /** Standard deviation of pitch, in semitones — the main intonation measure. */
  pitchVariation: number;
  intonation: Intonation;
  /** Average level of voiced speech, in dBFS (0 is the loudest possible). */
  loudnessDb: number;
  /** Fraction of the clip that contained voiced speech, 0..1. */
  voicedRatio: number;
  /** Pitch over time in Hz, one value per bucket; null where there was no voice. */
  contour: (number | null)[];
};

const FRAME = 512; // 32 ms at 16 kHz
const HOP = 320; // 20 ms
const MIN_HZ = 60;
const MAX_HZ = 500;
const YIN_THRESHOLD = 0.15;
const CONTOUR_POINTS = 40;

/**
 * Measures pitch, intonation and loudness of a voice recording. Pure TypeScript, no model.
 * Returns null when the clip has too little voiced speech to measure.
 */
export function analyzeVoice({ samples, sampleRate }: PcmAudio): VoiceAnalysis | null {
  const minLag = Math.floor(sampleRate / MAX_HZ);
  const maxLag = Math.ceil(sampleRate / MIN_HZ);

  const frameCount = Math.max(0, Math.floor((samples.length - FRAME - maxLag) / HOP));
  const rms = new Float32Array(frameCount);
  let peakRms = 0;
  for (let f = 0; f < frameCount; f++) {
    rms[f] = frameRms(samples, f * HOP);
    peakRms = Math.max(peakRms, rms[f]);
  }
  // Skip frames that are silence or background noise relative to the speech.
  const gate = Math.max(0.003, peakRms * 0.1);

  const pitch: (number | null)[] = [];
  for (let f = 0; f < frameCount; f++) {
    pitch.push(rms[f] >= gate ? yin(samples, f * HOP, minLag, maxLag, sampleRate) : null);
  }

  const cleaned = removeOctaveErrors(pitch);
  const voiced = cleaned.filter((p): p is number => p !== null);
  if (voiced.length < 10) return null;

  const pitchHz = median(voiced);
  const semis = voiced.map(p => 12 * Math.log2(p / pitchHz));
  const pitchVariation = std(semis);
  const sortedSemis = [...semis].sort((a, b) => a - b);
  const pitchRangeSemitones = quantile(sortedSemis, 0.9) - quantile(sortedSemis, 0.1);

  let voicedRms = 0;
  for (let f = 0; f < frameCount; f++) if (cleaned[f] !== null) voicedRms += rms[f] ** 2;
  const loudnessDb = 10 * Math.log10(voicedRms / voiced.length);

  return {
    pitchHz,
    tone: pitchHz < 140 ? 'Deep' : pitchHz < 210 ? 'Medium' : 'High',
    pitchRangeSemitones,
    pitchVariation,
    intonation: pitchVariation < 1.5 ? 'Monotone' : pitchVariation < 4 ? 'Natural' : 'Expressive',
    loudnessDb,
    voicedRatio: voiced.length / frameCount,
    contour: bucket(cleaned, CONTOUR_POINTS),
  };
}

function frameRms(x: Float32Array, start: number): number {
  let sum = 0;
  for (let i = start; i < start + FRAME; i++) sum += x[i] * x[i];
  return Math.sqrt(sum / FRAME);
}

/** YIN pitch estimate for one frame; null when the frame isn't clearly voiced. */
function yin(
  x: Float32Array,
  start: number,
  minLag: number,
  maxLag: number,
  sampleRate: number,
): number | null {
  const d = new Float32Array(maxLag + 1);
  for (let lag = 1; lag <= maxLag; lag++) {
    let sum = 0;
    for (let i = start; i < start + FRAME; i++) {
      const diff = x[i] - x[i + lag];
      sum += diff * diff;
    }
    d[lag] = sum;
  }

  // Cumulative mean normalized difference.
  let running = 0;
  for (let lag = 1; lag <= maxLag; lag++) {
    running += d[lag];
    d[lag] = running > 0 ? (d[lag] * lag) / running : 1;
  }

  for (let lag = minLag; lag < maxLag; lag++) {
    if (d[lag] < YIN_THRESHOLD) {
      while (lag + 1 < maxLag && d[lag + 1] < d[lag]) lag++;
      // Parabolic interpolation around the minimum for sub-sample precision.
      const a = d[lag - 1];
      const b = d[lag];
      const c = d[lag + 1];
      const denom = a - 2 * b + c;
      const shift = denom !== 0 ? (a - c) / (2 * denom) : 0;
      return sampleRate / (lag + shift);
    }
  }
  return null;
}

/** Drops isolated frames and pitch-halving/doubling errors far from the median. */
function removeOctaveErrors(pitch: (number | null)[]): (number | null)[] {
  const voiced = pitch.filter((p): p is number => p !== null);
  if (voiced.length === 0) return pitch;
  const mid = median(voiced);
  return pitch.map((p, i) => {
    if (p === null) return null;
    const isolated = pitch[i - 1] == null && pitch[i + 1] == null;
    const ratio = p / mid;
    return isolated || ratio > 1.8 || ratio < 0.55 ? null : p;
  });
}

function bucket(values: (number | null)[], points: number): (number | null)[] {
  const out: (number | null)[] = [];
  const size = values.length / points;
  for (let b = 0; b < points; b++) {
    const slice = values
      .slice(Math.floor(b * size), Math.floor((b + 1) * size))
      .filter((p): p is number => p !== null);
    out.push(slice.length > 0 ? median(slice) : null);
  }
  return out;
}

function median(values: number[]): number {
  return quantile(
    [...values].sort((a, b) => a - b),
    0.5,
  );
}

function quantile(sorted: number[], q: number): number {
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

function std(values: number[]): number {
  const mean = values.reduce((s, v) => s + v, 0) / values.length;
  return Math.sqrt(values.reduce((s, v) => s + (v - mean) ** 2, 0) / values.length);
}
