import { beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('expo-file-system', () => ({ File: class {}, Directory: class {}, Paths: {} }));
vi.mock('react-native', () => ({ Platform: { OS: 'ios' } }));

const transcribe = vi.fn();
const vadAccept = vi.fn();
const vadFlush = vi.fn();
const fakeNative = {
  createOfflineRecognizer: vi.fn(async () => ({ transcribe, dispose: vi.fn() })),
  createVad: vi.fn(async () => ({ accept: vadAccept, flush: vadFlush, isSpeech: false, dispose: vi.fn() })),
};
vi.mock('react-native-nitro-modules', () => ({ NitroModules: { createHybridObject: () => fakeNative } }));

const { ModelManager } = await import('../core/modelManager');
const { BUILT_IN_MODELS, STT_MODELS } = await import('../core/models');
const { formatTranscript } = await import('../stt/text');
const { SpeechToText } = await import('../stt/speechToText');

const segment = (startSec: number, seconds: number) => ({
  start: startSec * 16000,
  samples: new Float32Array(seconds * 16000).buffer,
});

describe('formatTranscript', () => {
  it('fixes the casing of Vietnamese output', () => {
    expect(formatTranscript('NHỮNG NƠI ĐÃ KHỐNG CHẾ ĐƯỢC CĂN BỆNH', 'vi')).toBe('Những nơi đã khống chế được căn bệnh');
  });

  it('capitalizes the English pronoun I', () => {
    expect(formatTranscript(" I THINK  I'M READY ", 'en')).toBe("I think I'm ready");
    expect(formatTranscript('IT IS MINE', 'en')).toBe('It is mine');
  });

  it('returns an empty string for silence', () => {
    expect(formatTranscript('  ', 'vi')).toBe('');
  });
});

describe('STT models', () => {
  it('has one model per language, all registered', () => {
    expect(STT_MODELS.map((m) => m.language).sort()).toEqual(['en', 'vi']);
    for (const m of STT_MODELS) {
      expect(BUILT_IN_MODELS).toContain(m);
      const names = m.files.map((f) => f.name);
      expect(names).toEqual(expect.arrayContaining([m.encoder, m.decoder, m.joiner, 'tokens.txt']));
      for (const f of m.files) expect(f.md5).toMatch(/^[0-9a-f]{32}$/);
    }
    expect(BUILT_IN_MODELS.some((m) => m.id === 'vad-silero')).toBe(true);
  });
});

describe('SpeechToText', () => {
  beforeEach(() => {
    vi.spyOn(ModelManager, 'ensure').mockResolvedValue('/models/x');
    vi.spyOn(ModelManager, 'directory').mockReturnValue('/models/stt/');
    vi.spyOn(ModelManager, 'path').mockReturnValue('/models/vad/silero_vad.onnx');
    transcribe.mockReset();
    vadAccept.mockReset();
    vadFlush.mockReset();
  });

  it('loads the model for the language', async () => {
    await SpeechToText.load('en');
    expect(fakeNative.createOfflineRecognizer).toHaveBeenLastCalledWith(
      expect.objectContaining({ encoder: '/models/stt/encoder.int8.onnx', decoder: '/models/stt/decoder.int8.onnx' }),
    );
  });

  it('transcribes a short clip in one pass at its own sample rate', async () => {
    transcribe.mockResolvedValue({ text: 'XIN CHÀO', tokens: [], timestamps: [] });
    const stt = await SpeechToText.load('vi');
    const result = await stt.transcribe({ samples: new Float32Array(44100 * 2), sampleRate: 44100 });
    expect(transcribe).toHaveBeenCalledWith(expect.any(ArrayBuffer), 44100);
    expect(result).toEqual({ text: 'Xin chào', segments: [{ text: 'Xin chào', start: 0, end: 2 }] });
    expect(vadAccept).not.toHaveBeenCalled();
  });

  it('splits long recordings at pauses', async () => {
    vadAccept.mockResolvedValueOnce([segment(1, 3)]).mockResolvedValue([]);
    vadFlush.mockResolvedValue([segment(40, 2)]);
    transcribe.mockResolvedValueOnce({ text: 'MỘT', tokens: [], timestamps: [] });
    transcribe.mockResolvedValueOnce({ text: 'HAI', tokens: [], timestamps: [] });
    const stt = await SpeechToText.load('vi');
    const result = await stt.transcribe({ samples: new Float32Array(16000 * 45), sampleRate: 16000 });
    expect(vadAccept).toHaveBeenCalledTimes(5); // 45 s fed 10 s at a time
    expect(result.text).toBe('Một Hai');
    expect(result.segments).toEqual([
      { text: 'Một', start: 1, end: 4 },
      { text: 'Hai', start: 40, end: 42 },
    ]);
  });

  it('rejects an empty recording', async () => {
    const stt = await SpeechToText.load('vi');
    await expect(stt.transcribe({ samples: new Float32Array(0), sampleRate: 16000 })).rejects.toMatchObject({
      code: 'invalid-audio',
    });
  });
});

describe('SttSession', () => {
  it('emits utterances in order and returns the full transcript', async () => {
    vadAccept.mockReset().mockResolvedValueOnce([]).mockResolvedValueOnce([segment(0, 1)]);
    vadFlush.mockReset().mockResolvedValue([segment(2, 1)]);
    transcribe
      .mockReset()
      .mockResolvedValueOnce({ text: 'HELLO', tokens: [], timestamps: [] })
      .mockResolvedValueOnce({ text: 'WORLD', tokens: [], timestamps: [] });
    const stt = await SpeechToText.load('en');
    const results: string[] = [];
    const session = await stt.createSession({ onResult: (s) => results.push(s.text) });

    session.feed(new Float32Array(48000), 48000);
    session.feed(new Float32Array(48000), 48000);
    const transcript = await session.stop();

    expect(new Float32Array(vadAccept.mock.calls[0]![0] as ArrayBuffer)).toHaveLength(16000); // resampled
    expect(results).toEqual(['Hello', 'World']);
    expect(transcript.text).toBe('Hello World');
    expect(() => session.feed(new Float32Array(10), 16000)).toThrow();
  });

  it('reports errors through stop()', async () => {
    vadAccept.mockReset().mockRejectedValue(new Error('boom'));
    vadFlush.mockReset().mockResolvedValue([]);
    const stt = await SpeechToText.load('en');
    const onError = vi.fn();
    const session = await stt.createSession({ onError });
    await session.feed(new Float32Array(1600), 16000);
    expect(onError).toHaveBeenCalled();
    await expect(session.stop()).rejects.toThrow('boom');
  });
});
