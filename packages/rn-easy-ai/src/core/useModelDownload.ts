import { useCallback, useEffect, useRef, useState } from 'react';

import { ModelManager, type DownloadProgress } from './modelManager';

export type ModelDownloadStatus = 'idle' | 'downloading' | 'done' | 'error';

export interface ModelDownload {
  status: ModelDownloadStatus;
  /** Latest progress while downloading, `null` otherwise. `fraction` is -1 when the size is unknown. */
  progress: DownloadProgress | null;
  error: Error | null;
  /** Approximate download size, for showing before the user starts. */
  sizeMb: number;
  /** Starts (or joins) the download. Resolves with the model's local URI, or `null` on failure. */
  start: () => Promise<string | null>;
}

/**
 * Download state for one model, with no UI: draw your own progress bar.
 *
 * ```tsx
 * const { status, progress, sizeMb, start } = useModelDownload('kokoro-en');
 * if (status === 'idle') return <Button title={`Download (${sizeMb} MB)`} onPress={start} />;
 * if (status === 'downloading') return <ProgressBar value={progress?.fraction ?? -1} />;
 * ```
 */
export function useModelDownload(id: string): ModelDownload {
  const initial = (): ModelDownloadStatus => (ModelManager.isDownloaded(id) ? 'done' : 'idle');
  const [status, setStatus] = useState<ModelDownloadStatus>(initial);
  const [progress, setProgress] = useState<DownloadProgress | null>(null);
  const [error, setError] = useState<Error | null>(null);
  // The model id the component currently shows: late updates for another id are ignored.
  const current = useRef(id);

  useEffect(() => {
    current.current = id;
    setStatus(initial());
    setProgress(null);
    setError(null);
    return () => {
      current.current = '';
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id]);

  const start = useCallback(async (): Promise<string | null> => {
    const isCurrent = () => current.current === id;
    setStatus('downloading');
    setError(null);
    let lastPercent = -2;
    try {
      const uri = await ModelManager.ensure(id, {
        onProgress: (p) => {
          // Re-render at most once per percent, not on every network chunk.
          const percent = p.fraction < 0 ? -1 : Math.floor(p.fraction * 100);
          if (percent === lastPercent || !isCurrent()) return;
          lastPercent = percent;
          setProgress(p);
        },
      });
      if (isCurrent()) {
        setStatus('done');
        setProgress(null);
      }
      return uri;
    } catch (e) {
      if (isCurrent()) {
        setStatus('error');
        setError(e instanceof Error ? e : new Error(String(e)));
        setProgress(null);
      }
      return null;
    }
  }, [id]);

  return { status, progress, error, sizeMb: ModelManager.get(id).sizeMb, start };
}
