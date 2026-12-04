import { beforeEach, describe, expect, it, vi } from 'vitest';

const GB = 1024 ** 3;
const MB = 1024 ** 2;

const llama = vi.hoisted(() => ({
  initLlama: vi.fn(),
  completion: vi.fn(),
  stopCompletion: vi.fn(async () => {}),
  release: vi.fn(async () => {}),
}));
const device = vi.hoisted(() => ({ totalBytes: 8 * 1024 ** 3, availableBytes: 4 * 1024 ** 3, downloaded: true }));

vi.mock('llama.rn', () => ({ initLlama: llama.initLlama }));
vi.mock('../core/runtime', () => ({
  memoryInfo: () => ({ totalBytes: device.totalBytes, availableBytes: device.availableBytes }),
}));
vi.mock('../core/modelManager', () => ({
  ModelManager: {
    isDownloaded: () => device.downloaded,
    path: (id: string) => `file:///models/${id}/model.gguf`,
  },
}));

const { LocalLLM, DEFAULT_SYSTEM_PROMPT } = await import('../llm/localLlm');
const { LLM_MODELS } = await import('../core/models');

function completionResult(overrides: Record<string, unknown> = {}) {
  return {
    text: ' Xin chào! ',
    tokens_predicted: 4,
    timings: { predicted_per_second: 20 },
    interrupted: false,
    context_full: false,
    stopped_limit: 0,
    ...overrides,
  };
}

beforeEach(() => {
  vi.clearAllMocks();
  device.totalBytes = 8 * GB;
  device.availableBytes = 4 * GB;
  device.downloaded = true;
  llama.initLlama.mockResolvedValue({
    completion: llama.completion,
    stopCompletion: llama.stopCompletion,
    release: llama.release,
  });
  llama.completion.mockResolvedValue(completionResult());
});

describe('LLM catalog', () => {
  it('pins every LLM file with a size and checksum, stored where the OS never deletes it', () => {
    for (const model of LLM_MODELS) {
      expect(model.storage).toBe('persistent');
      for (const file of model.files) {
        expect(file.bytes).toBeGreaterThan(0);
        expect(file.md5).toMatch(/^[0-9a-f]{32}$/);
        expect(file.url).toMatch(/^https:\/\/huggingface\.co\/Qwen\/.+\/resolve\/[0-9a-f]{40}\//);
      }
    }
  });
});

describe('LocalLLM.recommendedModel', () => {
  it('picks the 1.5B model on 6 GB+ devices and the 0.5B model below', () => {
    device.totalBytes = 8 * GB;
    expect(LocalLLM.recommendedModel()).toBe('qwen2.5-1.5b');
    device.totalBytes = 4 * GB;
    expect(LocalLLM.recommendedModel()).toBe('qwen2.5-0.5b');
    device.totalBytes = 2 * GB;
    expect(LocalLLM.recommendedModel()).toBe('qwen2.5-0.5b');
  });
});

describe('LocalLLM.load', () => {
  it('never downloads: refuses a model that is not on the device', async () => {
    device.downloaded = false;
    await expect(LocalLLM.load({ model: 'qwen2.5-0.5b' })).rejects.toMatchObject({ code: 'not-downloaded' });
    expect(llama.initLlama).not.toHaveBeenCalled();
  });

  it('refuses to load when the app does not have enough memory', async () => {
    device.availableBytes = 500 * MB;
    await expect(LocalLLM.load({ model: 'qwen2.5-1.5b' })).rejects.toMatchObject({ code: 'insufficient-memory' });
    expect(llama.initLlama).not.toHaveBeenCalled();
  });

  it('loads when available memory is unknown', async () => {
    device.availableBytes = 0;
    await LocalLLM.load({ model: 'qwen2.5-0.5b' });
    expect(llama.initLlama).toHaveBeenCalledWith(
      expect.objectContaining({ model: 'file:///models/qwen2.5-0.5b/model.gguf', n_ctx: 2048, n_gpu_layers: 99 }),
    );
  });

  it('wraps native load errors', async () => {
    llama.initLlama.mockRejectedValue(new Error('bad magic'));
    await expect(LocalLLM.load({ model: 'qwen2.5-0.5b' })).rejects.toMatchObject({ code: 'llm-failed' });
  });
});

describe('LocalLLM.chat', () => {
  it('adds the default system prompt and returns the trimmed reply', async () => {
    const llm = await LocalLLM.load({ model: 'qwen2.5-0.5b' });
    const result = await llm.chat([{ role: 'user', content: 'Chào bạn' }]);

    const params = llama.completion.mock.calls[0]![0];
    expect(params.messages[0]).toEqual({ role: 'system', content: DEFAULT_SYSTEM_PROMPT });
    expect(params.n_predict).toBe(512);
    expect(result).toEqual({ text: 'Xin chào!', tokens: 4, tokensPerSecond: 20, stoppedBy: 'end' });
  });

  it("keeps the caller's own system message", async () => {
    const llm = await LocalLLM.load({ model: 'qwen2.5-0.5b' });
    const messages = [
      { role: 'system' as const, content: 'Chỉ trả lời có hoặc không.' },
      { role: 'user' as const, content: 'Trời mưa không?' },
    ];
    await llm.chat(messages);
    expect(llama.completion.mock.calls[0]![0].messages).toEqual(messages);
  });

  it('streams tokens to onToken', async () => {
    llama.completion.mockImplementation(async (_params, onData) => {
      onData({ token: 'Xin' });
      onData({ token: ' chào' });
      return completionResult();
    });
    const llm = await LocalLLM.load({ model: 'qwen2.5-0.5b' });
    const tokens: string[] = [];
    await llm.chat([{ role: 'user', content: 'Hi' }], { onToken: (t) => tokens.push(t) });
    expect(tokens).toEqual(['Xin', ' chào']);
  });

  it('reports why generation ended', async () => {
    const llm = await LocalLLM.load({ model: 'qwen2.5-0.5b' });
    llama.completion.mockResolvedValueOnce(completionResult({ interrupted: true }));
    expect((await llm.chat([])).stoppedBy).toBe('stop');
    llama.completion.mockResolvedValueOnce(completionResult({ context_full: true }));
    expect((await llm.chat([])).stoppedBy).toBe('context-full');
    llama.completion.mockResolvedValueOnce(completionResult({ stopped_limit: 1 }));
    expect((await llm.chat([])).stoppedBy).toBe('max-tokens');
  });

  it('allows one reply at a time', async () => {
    let finish!: () => void;
    llama.completion.mockImplementation(() => new Promise((resolve) => (finish = () => resolve(completionResult()))));
    const llm = await LocalLLM.load({ model: 'qwen2.5-0.5b' });
    const first = llm.chat([{ role: 'user', content: 'a' }]);
    await expect(llm.chat([{ role: 'user', content: 'b' }])).rejects.toMatchObject({ code: 'llm-busy' });
    finish();
    await first;
    llama.completion.mockResolvedValue(completionResult());
    await expect(llm.chat([{ role: 'user', content: 'c' }])).resolves.toBeDefined();
  });

  it('wraps native generation errors and stays usable', async () => {
    const llm = await LocalLLM.load({ model: 'qwen2.5-0.5b' });
    llama.completion.mockRejectedValueOnce(new Error('decode failed'));
    await expect(llm.chat([])).rejects.toMatchObject({ code: 'llm-failed' });
    await expect(llm.chat([])).resolves.toBeDefined();
  });

  it('stops a running reply and waits for it before freeing memory', async () => {
    let finish!: () => void;
    llama.completion.mockImplementation(
      () => new Promise((resolve) => (finish = () => resolve(completionResult({ interrupted: true })))),
    );
    llama.stopCompletion.mockImplementation(async () => finish());
    const llm = await LocalLLM.load({ model: 'qwen2.5-0.5b' });
    const reply = llm.chat([{ role: 'user', content: 'a' }]);
    await llm.dispose();
    expect(llama.stopCompletion).toHaveBeenCalled();
    expect(llama.release.mock.invocationCallOrder[0]).toBeGreaterThan(llama.stopCompletion.mock.invocationCallOrder[0]!);
    expect((await reply).stoppedBy).toBe('stop');
  });

  it('refuses to chat after dispose and releases native memory once', async () => {
    const llm = await LocalLLM.load({ model: 'qwen2.5-0.5b' });
    await llm.dispose();
    await llm.dispose();
    expect(llama.release).toHaveBeenCalledTimes(1);
    await expect(llm.chat([])).rejects.toMatchObject({ code: 'llm-failed' });
  });
});
