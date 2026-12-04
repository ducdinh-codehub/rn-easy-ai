import { initLlama, type LlamaContext, type NativeCompletionResult } from 'llama.rn';

import { OnDeviceAIError } from '../core/errors';
import { ModelManager } from '../core/modelManager';
import { LLM_MODELS, type LlmModelSpec } from '../core/models';
import { memoryInfo } from '../core/runtime';

export type LlmModelId = 'qwen2.5-0.5b' | 'qwen2.5-1.5b';

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface LoadLlmOptions {
  model: LlmModelId;
  /** Tokens of conversation the model can see at once. Defaults to 2048. */
  contextSize?: number;
  /** Runs on the GPU (Metal on iOS) when available. Defaults to true; falls back to CPU. */
  gpu?: boolean;
  threads?: number;
  /** Replaces {@linkcode DEFAULT_SYSTEM_PROMPT}. Ignored when a chat starts with its own system message. */
  systemPrompt?: string;
}

export interface GenerateOptions {
  /** Defaults to 512. */
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  topK?: number;
  stop?: string[];
  /** Called with each new piece of text as it is generated. */
  onToken?: (token: string) => void;
}

export interface ChatResult {
  text: string;
  tokens: number;
  tokensPerSecond: number;
  /** Why generation ended. `context-full` means the conversation is too long: drop old messages. */
  stoppedBy: 'end' | 'max-tokens' | 'stop' | 'context-full';
}

/** Default system prompt (Vietnamese): answer briefly, admit uncertainty, refuse harmful requests. */
export const DEFAULT_SYSTEM_PROMPT =
  'Bạn là trợ lý AI chạy trực tiếp trên điện thoại. Trả lời ngắn gọn, chính xác, bằng ngôn ngữ của người dùng. ' +
  'Nếu không chắc chắn, hãy nói rằng bạn không biết thay vì tự bịa ra câu trả lời. ' +
  'Từ chối các yêu cầu gây hại, nguy hiểm hoặc trái pháp luật.';

// Qwen2.5's recommended sampling settings.
const DEFAULTS = { maxTokens: 512, temperature: 0.7, topP: 0.8, topK: 20, repeatPenalty: 1.05 };

const MB = 1024 * 1024;

function llmSpec(id: string): LlmModelSpec {
  const found = LLM_MODELS.find((m) => m.id === id);
  if (!found) throw new OnDeviceAIError('model-not-found', `Unknown LLM "${id}".`);
  return found;
}

function failed(action: string, e: unknown): OnDeviceAIError {
  if (e instanceof OnDeviceAIError) return e;
  return new OnDeviceAIError('llm-failed', `${action}: ${e instanceof Error ? e.message : String(e)}`);
}

function stoppedBy(result: NativeCompletionResult): ChatResult['stoppedBy'] {
  if (result.interrupted) return 'stop';
  if (result.context_full) return 'context-full';
  if (result.stopped_limit) return 'max-tokens';
  return 'end';
}

/**
 * A chat model that runs fully on the device. Loading never touches the network: download
 * the model first (e.g. after the user picks one) with `ModelManager.ensure(id)`.
 *
 * ```ts
 * const id = LocalLLM.recommendedModel();
 * await ModelManager.ensure(id, { onProgress: (p) => setProgress(p.fraction) });
 * const llm = await LocalLLM.load({ model: id });
 * const { text } = await llm.chat([{ role: 'user', content: 'Xin chào!' }], { onToken: append });
 * ```
 */
export class LocalLLM {
  static readonly models: readonly LlmModelSpec[] = LLM_MODELS;

  readonly model: LlmModelId;
  private context: LlamaContext | null;
  private readonly systemPrompt: string;
  private running: Promise<unknown> | null = null;

  private constructor(model: LlmModelId, context: LlamaContext, systemPrompt: string) {
    this.model = model;
    this.context = context;
    this.systemPrompt = systemPrompt;
  }

  /** The largest model recommended for this device's RAM. */
  static recommendedModel(): LlmModelId {
    const ramGb = memoryInfo().totalBytes / 1024 / MB;
    const fitting = LLM_MODELS.filter((m) => ramGb >= m.minDeviceRamGb);
    const pick = fitting.length > 0 ? fitting[fitting.length - 1]! : LLM_MODELS[0]!;
    return pick.id as LlmModelId;
  }

  static async load(options: LoadLlmOptions): Promise<LocalLLM> {
    const spec = llmSpec(options.model);
    if (!ModelManager.isDownloaded(spec.id)) {
      throw new OnDeviceAIError(
        'not-downloaded',
        `${spec.id} is not downloaded. Call ModelManager.ensure('${spec.id}') first.`,
      );
    }

    // Loading a model that doesn't fit gets the app killed by the OS, so refuse up front.
    const { availableBytes } = memoryInfo();
    if (availableBytes > 0 && availableBytes < spec.ramMb * MB) {
      throw new OnDeviceAIError(
        'insufficient-memory',
        `${spec.id} needs about ${spec.ramMb} MB of memory, only ${Math.floor(availableBytes / MB)} MB is available.`,
      );
    }

    try {
      const context = await initLlama({
        model: ModelManager.path(spec.id),
        n_ctx: options.contextSize ?? 2048,
        n_gpu_layers: options.gpu === false ? 0 : 99,
        ...(options.threads != null ? { n_threads: options.threads } : {}),
        // Weights are memory-mapped, so the OS can page them out instead of killing the app.
        use_mmap: true,
        use_mlock: false,
      });
      return new LocalLLM(options.model, context, options.systemPrompt ?? DEFAULT_SYSTEM_PROMPT);
    } catch (e) {
      throw failed(`Could not load ${spec.id}`, e);
    }
  }

  /** Generates the assistant's reply to a conversation. One reply at a time per model. */
  async chat(messages: ChatMessage[], options: GenerateOptions = {}): Promise<ChatResult> {
    const context = this.context;
    if (!context) throw new OnDeviceAIError('llm-failed', 'This model was disposed.');
    if (this.running) throw new OnDeviceAIError('llm-busy', 'A reply is already being generated. Call stop() first.');

    const withSystem: ChatMessage[] =
      messages[0]?.role === 'system' ? messages : [{ role: 'system', content: this.systemPrompt }, ...messages];

    const job = context.completion(
      {
        messages: withSystem,
        n_predict: options.maxTokens ?? DEFAULTS.maxTokens,
        temperature: options.temperature ?? DEFAULTS.temperature,
        top_p: options.topP ?? DEFAULTS.topP,
        top_k: options.topK ?? DEFAULTS.topK,
        penalty_repeat: DEFAULTS.repeatPenalty,
        ...(options.stop ? { stop: options.stop } : {}),
      },
      options.onToken ? (data) => options.onToken!(data.token) : undefined,
    );
    this.running = job;
    try {
      const result = await job;
      return {
        text: result.text.trim(),
        tokens: result.tokens_predicted,
        tokensPerSecond: result.timings?.predicted_per_second ?? 0,
        stoppedBy: stoppedBy(result),
      };
    } catch (e) {
      throw failed('Generation failed', e);
    } finally {
      this.running = null;
    }
  }

  /** Stops the reply being generated. `chat()` then resolves with the text so far. */
  async stop(): Promise<void> {
    if (this.running && this.context) await this.context.stopCompletion().catch(() => {});
  }

  /** Frees the model's memory. Call it when leaving the chat screen. */
  async dispose(): Promise<void> {
    const context = this.context;
    this.context = null;
    if (!context) return;
    // Wait for a running reply to end before freeing the memory it is using.
    const running = this.running;
    if (running) {
      await context.stopCompletion().catch(() => {});
      await running.catch(() => {});
    }
    await context.release();
  }
}
