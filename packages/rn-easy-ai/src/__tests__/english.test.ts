import { beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({
  createKokoroTts: vi.fn(),
  generate: vi.fn(),
  ensure: vi.fn(async () => 'file:///models/kokoro-en/model.int8.onnx'),
}));

vi.mock('expo-file-system', () => ({ File: class {}, Directory: class {}, Paths: {} }));
vi.mock('react-native', () => ({ Platform: { OS: 'ios' } }));
vi.mock('../native', () => ({ native: () => ({ createKokoroTts: mocks.createKokoroTts }) }));
vi.mock('../core/modelManager', () => ({
  ModelManager: { ensure: mocks.ensure, directory: () => 'file:///models/kokoro-en/' },
}));

const { KokoroEnglish, KOKORO_EN_VOICES } = await import('../tts/kokoroEnglish');
const { chunkEnglish } = await import('../tts/text/chunk.en');
const { BUILT_IN_MODELS } = await import('../core/models');

beforeEach(() => {
  vi.clearAllMocks();
  mocks.generate.mockImplementation(async () => ({ samples: new Float32Array(10).buffer, sampleRate: 24000 }));
  mocks.createKokoroTts.mockResolvedValue({ sampleRate: 24000, generate: mocks.generate, dispose: vi.fn() });
});

describe('chunkEnglish', () => {
  it('packs whole sentences up to the limit', () => {
    expect(chunkEnglish('Hello there. How are you? I am fine!', 30)).toEqual([
      'Hello there. How are you?',
      'I am fine!',
    ]);
  });

  it('splits on new lines and drops empty text', () => {
    expect(chunkEnglish('First line\nSecond line\n\n')).toEqual(['First line Second line']);
    expect(chunkEnglish('  ')).toEqual([]);
  });

  it('splits an over-long sentence between words', () => {
    const batches = chunkEnglish('one two three four five six', 10);
    expect(batches).toEqual(['one two', 'three four', 'five six']);
  });

  it('keeps numbers and abbreviations intact', () => {
    expect(chunkEnglish('It costs $12.50 today.')).toEqual(['It costs $12.50 today.']);
    expect(chunkEnglish('She said "Yes." Then she left.', 20)).toEqual(['She said "Yes."', 'Then she left.']);
  });
});

describe('Kokoro English catalog', () => {
  it('pins every file with a size and checksum', () => {
    const model = BUILT_IN_MODELS.find((m) => m.id === 'kokoro-en')!;
    expect(model.files.map((f) => f.name)).toContain('espeak-ng-data/lang/gmw/en-US');
    for (const file of model.files) {
      expect(file.bytes).toBeGreaterThan(0);
      expect(file.md5).toMatch(/^[0-9a-f]{32}$/);
      expect(file.url).toContain('/resolve/57adb37fc0e8d4bd430cfc1b8f8c2294945b9af2/');
    }
  });
});

describe('KOKORO_EN_VOICES', () => {
  it('maps the 28 English voices to their speaker ids in voices.bin', () => {
    expect(KOKORO_EN_VOICES).toHaveLength(28);
    expect(KOKORO_EN_VOICES.find((v) => v.id === 'af_heart')).toEqual({
      id: 'af_heart', label: 'Heart', gender: 'female', accent: 'us', speakerId: 3,
    });
    expect(KOKORO_EN_VOICES.find((v) => v.id === 'bm_lewis')).toMatchObject({ gender: 'male', accent: 'gb', speakerId: 27 });
  });
});

describe('KokoroEnglish', () => {
  it('loads the US lexicon by default', async () => {
    await KokoroEnglish.load();
    expect(mocks.ensure).toHaveBeenCalledWith('kokoro-en', expect.anything());
    expect(mocks.createKokoroTts).toHaveBeenCalledWith({
      model: 'file:///models/kokoro-en/model.int8.onnx',
      voices: 'file:///models/kokoro-en/voices.bin',
      tokens: 'file:///models/kokoro-en/tokens.txt',
      dataDir: 'file:///models/kokoro-en/espeak-ng-data',
      lexicon: 'file:///models/kokoro-en/lexicon-us-en.txt',
      lang: 'en-us',
      threads: 2,
    });
  });

  it('loads the British lexicon and espeak voice for accent gb', async () => {
    await KokoroEnglish.load({ accent: 'gb' });
    expect(mocks.createKokoroTts).toHaveBeenCalledWith(
      expect.objectContaining({ lexicon: 'file:///models/kokoro-en/lexicon-gb-en.txt', lang: 'en' }),
    );
  });

  it('uses the chosen voice and streams each sentence batch', async () => {
    const tts = await KokoroEnglish.load();
    const chunks: number[] = [];
    const audio = await tts.synthesize('Hello.', { voice: 'bf_emma', speed: 1.2, onChunk: (_c, i) => chunks.push(i) });
    expect(mocks.generate).toHaveBeenCalledWith('Hello.', 21, 1.2);
    expect(chunks).toEqual([0]);
    expect(audio.sampleRate).toBe(24000);
  });

  it('defaults to a voice matching the accent', async () => {
    await (await KokoroEnglish.load()).synthesize('Hi.');
    expect(mocks.generate).toHaveBeenLastCalledWith('Hi.', 3, 1);
    await (await KokoroEnglish.load({ accent: 'gb' })).synthesize('Hi.');
    expect(mocks.generate).toHaveBeenLastCalledWith('Hi.', 21, 1);
  });

  it('rejects unknown voices', async () => {
    const tts = await KokoroEnglish.load();
    await expect(tts.synthesize('Hi.', { voice: 'xx' as never })).rejects.toMatchObject({ code: 'model-not-found' });
  });
});
