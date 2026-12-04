import { beforeEach, describe, expect, it, vi } from 'vitest';

// A minimal stand-in for React: one render, state setters record every value they get.
const react = vi.hoisted(() => {
  const state = { values: [] as unknown[], updates: [] as unknown[][], cleanups: [] as (() => void)[] };
  return {
    state,
    useState: (init: unknown) => {
      const i = state.values.length;
      state.values.push(typeof init === 'function' ? (init as () => unknown)() : init);
      state.updates.push([]);
      return [state.values[i], (v: unknown) => { state.values[i] = v; state.updates[i]!.push(v); }];
    },
    useRef: (init: unknown) => ({ current: init }),
    useCallback: (fn: unknown) => fn,
    useEffect: (fn: () => (() => void) | void) => { const c = fn(); if (c) state.cleanups.push(c); },
  };
});
const manager = vi.hoisted(() => ({ downloaded: false, ensure: vi.fn() }));

vi.mock('react', () => react);
vi.mock('../core/modelManager', () => ({
  ModelManager: {
    isDownloaded: () => manager.downloaded,
    get: () => ({ sizeMb: 149 }),
    ensure: manager.ensure,
  },
}));

const { useModelDownload } = await import('../core/useModelDownload');

const STATUS = 0;
const PROGRESS = 1;
const ERROR = 2;

beforeEach(() => {
  react.state.values = [];
  react.state.updates = [];
  react.state.cleanups = [];
  manager.downloaded = false;
  manager.ensure.mockReset();
});

describe('useModelDownload', () => {
  it('starts idle with the model size, or done when already downloaded', () => {
    expect(useModelDownload('kokoro-en')).toMatchObject({ status: 'idle', progress: null, sizeMb: 149 });
    react.state.values = [];
    react.state.updates = [];
    manager.downloaded = true;
    expect(useModelDownload('kokoro-en').status).toBe('done');
  });

  it('reports progress at most once per percent, then done', async () => {
    manager.ensure.mockImplementation(async (_id, { onProgress }) => {
      for (const fraction of [0.001, 0.004, 0.5, 0.505, 1]) onProgress({ written: 0, total: 100, fraction });
      return 'file:///model';
    });
    const { start } = useModelDownload('kokoro-en');
    await expect(start()).resolves.toBe('file:///model');

    const fractions = react.state.updates[PROGRESS]!.filter(Boolean).map((p) => (p as { fraction: number }).fraction);
    expect(fractions).toEqual([0.001, 0.5, 1]);
    expect(react.state.updates[STATUS]!.slice(-2)).toEqual(['downloading', 'done']);
  });

  it('reports errors instead of throwing', async () => {
    manager.ensure.mockRejectedValue(new Error('offline'));
    const { start } = useModelDownload('kokoro-en');
    await expect(start()).resolves.toBeNull();
    expect(react.state.values[STATUS]).toBe('error');
    expect((react.state.values[ERROR] as Error).message).toBe('offline');
  });

  it('ignores progress that arrives after unmount', async () => {
    let report!: (fraction: number) => void;
    let finish!: () => void;
    manager.ensure.mockImplementation(
      (_id, { onProgress }) =>
        new Promise((resolve) => {
          report = (fraction) => onProgress({ written: 0, total: 100, fraction });
          finish = () => resolve('file:///model');
        }),
    );
    const { start } = useModelDownload('kokoro-en');
    const job = start();
    react.state.cleanups.forEach((c) => c()); // unmount
    const before = react.state.updates[PROGRESS]!.length;
    report(0.5);
    finish();
    await job;
    expect(react.state.updates[PROGRESS]!.length).toBe(before);
    expect(react.state.values[STATUS]).toBe('downloading');
  });
});
