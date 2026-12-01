import { Directory, File, Paths } from 'expo-file-system';

import { OnDeviceAIError } from './errors';
import { BUILT_IN_MODELS, type ModelFile, type ModelSpec } from './models';

export interface DownloadProgress {
  /** Bytes written so far, across all of the model's files. */
  written: number;
  /** Total bytes, or -1 when a server doesn't report sizes. */
  total: number;
  /** 0..1, or -1 when the total is unknown. */
  fraction: number;
}

export interface EnsureOptions {
  onProgress?: (progress: DownloadProgress) => void;
}

export interface ModelManagerConfig {
  /** Rewrites a download URL, for example to self-host every model on your own CDN. */
  resolveUrl?: (file: ModelFile, model: ModelSpec) => string;
}

const registry = new Map<string, ModelSpec>(BUILT_IN_MODELS.map((m) => [m.id, m]));
const inFlight = new Map<string, Promise<string>>();
let config: ModelManagerConfig = {};

function root(): Directory {
  return new Directory(Paths.document, 'ondevice-ai', 'models');
}

function modelDir(id: string): Directory {
  return new Directory(root(), id);
}

function spec(id: string): ModelSpec {
  const found = registry.get(id);
  if (!found) throw new OnDeviceAIError('model-not-found', `Unknown model "${id}".`);
  return found;
}

async function downloadFile(
  url: string,
  target: File,
  onBytes: (written: number, total: number) => void,
): Promise<void> {
  // Download under a temporary name so an interrupted download is never mistaken
  // for a complete model.
  const partial = new File(target.parentDirectory, `${target.name}.part`);
  if (partial.exists) partial.delete();

  try {
    // Rejects on non-2xx responses, so an error page is never saved as the model.
    // (The legacy createDownloadResumable crashes on iOS with Expo SDK 58.)
    await File.downloadFileAsync(url, partial, {
      idempotent: true,
      onProgress: (p) => onBytes(p.bytesWritten, p.totalBytes),
    });
  } catch (e) {
    if (partial.exists) partial.delete();
    const reason = e instanceof Error ? e.message : String(e);
    throw new OnDeviceAIError('download-failed', `Download failed: ${url} (${reason})`);
  }
  if (target.exists) target.delete();
  partial.move(target);
}

export const ModelManager = {
  configure(next: ModelManagerConfig): void {
    config = { ...config, ...next };
  },

  /** Adds or replaces a model in the catalog, e.g. your own fine-tuned model. */
  register(model: ModelSpec): void {
    registry.set(model.id, model);
  },

  get(id: string): ModelSpec {
    return spec(id);
  },

  list(): ModelSpec[] {
    return [...registry.values()];
  },

  /** Local folder of a model (whether or not it is downloaded yet). */
  directory(id: string): string {
    return modelDir(spec(id).id).uri;
  },

  /** Local URI of one file of a model. Defaults to its first file. */
  path(id: string, fileName?: string): string {
    const model = spec(id);
    const name = fileName ?? model.files[0]?.name;
    if (!name) throw new OnDeviceAIError('model-not-found', `Model "${id}" has no files.`);
    return new File(modelDir(id), name).uri;
  },

  isDownloaded(id: string): boolean {
    const model = spec(id);
    return model.files.every((f) => new File(modelDir(id), f.name).exists);
  },

  /**
   * Downloads the model if needed and returns the local URI of its first file.
   * Concurrent calls for the same model share one download.
   */
  ensure(id: string, options: EnsureOptions = {}): Promise<string> {
    const model = spec(id);
    if (this.isDownloaded(id)) return Promise.resolve(this.path(id));

    const running = inFlight.get(id);
    if (running) return running;

    const job = (async () => {
      const dir = modelDir(id);
      dir.create({ intermediates: true, idempotent: true });

      const knownTotal = model.files.every((f) => f.bytes != null)
        ? model.files.reduce((sum, f) => sum + (f.bytes ?? 0), 0)
        : -1;
      let finished = 0;

      for (const file of model.files) {
        const target = new File(dir, file.name);
        if (target.exists) {
          finished += target.size;
          continue;
        }
        const url = config.resolveUrl?.(file, model) ?? file.url;
        await downloadFile(url, target, (written, total) => {
          const all = knownTotal > 0 ? knownTotal : model.files.length === 1 && total > 0 ? total : -1;
          const done = finished + written;
          options.onProgress?.({ written: done, total: all, fraction: all > 0 ? done / all : -1 });
        });
        if (file.bytes != null && target.size !== file.bytes) {
          target.delete();
          throw new OnDeviceAIError(
            'size-mismatch',
            `${model.id}/${file.name} is ${target.size} bytes, expected ${file.bytes}. Deleted it, try again.`,
          );
        }
        finished += target.size;
      }
      return this.path(id);
    })();

    inFlight.set(id, job);
    return job.finally(() => inFlight.delete(id));
  },

  /**
   * Installs a model from files already on the device (bundled assets, sideloaded files)
   * instead of downloading it. `files` maps each of the model's file names to a local URI.
   */
  install(id: string, files: Record<string, string>): string {
    const model = spec(id);
    const dir = modelDir(id);
    dir.create({ intermediates: true, idempotent: true });
    for (const file of model.files) {
      const source = files[file.name];
      if (!source) throw new OnDeviceAIError('not-downloaded', `Missing "${file.name}" for model "${id}".`);
      const target = new File(dir, file.name);
      if (target.exists) target.delete();
      new File(source).copy(target);
    }
    return this.path(id);
  },

  /** Deletes a downloaded model to free space. */
  delete(id: string): void {
    const dir = modelDir(spec(id).id);
    if (dir.exists) dir.delete();
  },

  /** Total bytes used by downloaded models. */
  usedBytes(): number {
    const dir = root();
    return dir.exists ? dir.size ?? 0 : 0;
  },
};
