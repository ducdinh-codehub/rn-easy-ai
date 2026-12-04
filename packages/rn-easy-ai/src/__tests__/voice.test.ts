import { describe, expect, it, vi } from 'vitest';

vi.mock('expo-file-system', () => ({ File: class {}, Directory: class {}, Paths: {} }));
vi.mock('react-native', () => ({ Platform: { OS: 'ios' } }));
vi.mock('react-native-nitro-modules', () => ({ NitroModules: { createHybridObject: vi.fn() } }));

const { decodeWav, encodeWav } = await import('../core/wav');
const { analyzeVoice } = await import('../voice/analysis');
const { averageEmbeddings, cosineSimilarity } = await import('../voice/speakerVerifier');

function sine(hz: number, seconds: number, sampleRate = 16000, amplitude = 0.5): Float32Array {
  const out = new Float32Array(Math.round(seconds * sampleRate));
  for (let i = 0; i < out.length; i++) out[i] = amplitude * Math.sin((2 * Math.PI * hz * i) / sampleRate);
  return out;
}

describe('WAV', () => {
  it('round-trips 16-bit PCM', () => {
    const samples = sine(440, 0.1);
    const decoded = decodeWav(encodeWav(samples, 16000).buffer as ArrayBuffer);
    expect(decoded.sampleRate).toBe(16000);
    expect(decoded.samples).toHaveLength(samples.length);
    for (let i = 0; i < samples.length; i += 97) expect(decoded.samples[i]).toBeCloseTo(samples[i]!, 3);
  });

  it('reads past a stale data-chunk size', () => {
    const wav = encodeWav(sine(440, 0.1), 16000);
    new DataView(wav.buffer).setUint32(40, 0, true); // recorder never patched the header
    expect(decodeWav(wav.buffer as ArrayBuffer).samples).toHaveLength(1600);
  });
});

describe('analyzeVoice', () => {
  it('finds the pitch of a steady tone', () => {
    const result = analyzeVoice({ samples: sine(180, 1.5), sampleRate: 16000 });
    expect(result).not.toBeNull();
    expect(result!.pitchHz).toBeGreaterThan(175);
    expect(result!.pitchHz).toBeLessThan(185);
    expect(result!.tone).toBe('Medium');
    expect(result!.intonation).toBe('Monotone');
  });

  it('returns null for silence', () => {
    expect(analyzeVoice({ samples: new Float32Array(16000), sampleRate: 16000 })).toBeNull();
  });
});

describe('speaker math', () => {
  it('scores identical vectors as 1 and opposite as -1', () => {
    expect(cosineSimilarity([1, 2, 3], [1, 2, 3])).toBeCloseTo(1);
    expect(cosineSimilarity([1, 0], [-1, 0])).toBeCloseTo(-1);
  });

  it('averages unit embeddings to a unit-length vector', () => {
    const avg = averageEmbeddings([
      [1, 0],
      [0, 1],
    ]);
    expect(Math.hypot(...avg)).toBeCloseTo(1);
    expect(avg[0]).toBeCloseTo(avg[1]!);
  });
});
