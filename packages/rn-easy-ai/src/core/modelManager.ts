import { Directory, File, Paths } from 'expo-file-system';
import { Platform } from 'react-native';

import { native } from '../native';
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

// Models live in the cache folder by default: iOS and Android never back it up, so 100+ MB
// models don't end up in the user's iCloud or Google backup. The OS may clear it when
// storage is nearly full; `ensure` then downloads the model again.
function root(): Directory {
  migrateFromDocuments();
  return new Directory(Paths.cache, 'ondevice-ai', 'models');
}

// Models with `storage: 'persistent'` (LLMs) must keep working offline, so they go where
// the OS never deletes files: Application Support (flagged as excluded from iCloud backup)
// on iOS, and `no_backup` (never backed up by Android) on Android.
let persistentExcluded = false;
function persistentRoot(): Directory {
  const appData = Paths.document.parentDirectory;
  if (Platform.OS === 'android') return new Directory(appData, 'no_backup', 'ondevice-ai', 'models');
  const dir = new Directory(appData, 'Library', 'Application Support', 'ondevice-ai', 'models');
  if (!persistentExcluded) {
    dir.create({ intermediates: true, idempotent: true });
    persistentExcluded = native().excludeFromBackup(dir.uri);
  }
  return dir;
}

// expo-file-system 57 made move() and copy() async and added sync variants. Older
// versions only have the synchronous move() and copy().
type Relocatable = File | Directory;
function moveNow(from: Relocatable, to: Relocatable): void {
  if (typeof from.moveSync === 'function') from.moveSync(to);
  else (from as { move(to: Relocatable): void }).move(to);
}
function copyNow(from: File, to: File): void {
  if (typeof from.copySync === 'function') from.copySync(to);
  else (from as { copy(to: File): void }).copy(to);
}

let migrated = false;

// Versions up to 0.1.2 stored models in the documents folder, which is backed up.
// Move them once instead of downloading them again.
function migrateFromDocuments(): void {
  if (migrated) return;
  migrated = true;
  try {
    const legacy = new Directory(Paths.document, 'ondevice-ai', 'models');
    if (!legacy.exists) return;
    for (const entry of legacy.list()) {
      if (!(entry instanceof Directory)) continue;
      const dir = new Directory(Paths.cache, 'ondevice-ai', 'models', entry.name);
      dir.create({ intermediates: true, idempotent: true });
      for (const file of entry.list()) {
        if (!(file instanceof File) || file.name.endsWith('.part')) continue;
        const target = new File(dir, file.name);
        if (!target.exists) moveNow(file, target);
      }
    }
    new Directory(Paths.document, 'ondevice-ai').delete();
  } catch {
    // Not worth failing over: anything left behind is downloaded again when needed.
  }
}

function modelDir(id: string): Directory {
  return new Directory(spec(id).storage === 'persistent' ? persistentRoot() : root(), id);
}

// Space kept free after a download, so the app and OS still have room to work.
const DISK_MARGIN_BYTES = 200 * 1024 * 1024;

function checkDiskSpace(model: ModelSpec, dir: Directory): void {
  const needed = model.files
    .filter((f) => !new File(dir, f.name).exists)
    .reduce((sum, f) => sum + (f.bytes ?? 0), 0);
  if (needed === 0) return;
  const available = Paths.availableDiskSpace;
  if (available < needed + DISK_MARGIN_BYTES) {
    const mb = (bytes: number) => Math.ceil(bytes / 1024 / 1024);
    throw new OnDeviceAIError(
      'insufficient-storage',
      `${model.id} needs ${mb(needed + DISK_MARGIN_BYTES)} MB free, only ${mb(available)} MB available.`,
    );
  }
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
  // File names may include folders, e.g. `espeak-ng-data/en_dict`.
  target.parentDirectory.create({ intermediates: true, idempotent: true });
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
  moveNow(partial, target);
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
      checkDiskSpace(model, dir);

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
        // Catches a corrupted download, or a file on the server that was replaced.
        if (file.md5 != null && target.md5 !== file.md5) {
          target.delete();
          throw new OnDeviceAIError(
            'checksum-mismatch',
            `${model.id}/${file.name} does not match its expected checksum. Deleted it, try again.`,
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
      target.parentDirectory.create({ intermediates: true, idempotent: true });
      copyNow(new File(source), target);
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
    return [root(), persistentRoot()].reduce((sum, dir) => sum + (dir.exists ? dir.size ?? 0 : 0), 0);
  },
};
