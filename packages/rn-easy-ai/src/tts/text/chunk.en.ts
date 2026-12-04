// Split English text into sentence batches for low-latency playback: the first batch can play
// while the rest are still being synthesized. sherpa-onnx handles any length itself, so this is
// only about latency, not about the model's token limit. (No lookbehind: Hermes lacks it.)

const DEFAULT_MAX_CHARS = 300;

// A sentence: anything up to end punctuation that is followed by a space (so `$12.50` and
// `v2.0` stay whole), or up to the end of a line.
const SENTENCE = /(?:[^.!?…\n]|[.!?…](?![\s"')\]]|$))+(?:[.!?…]+["')\]]*(?=\s|$)|\n|$)/g;

function packWords(sentence: string, maxChars: number): string[] {
  const parts: string[] = [];
  let current = '';
  for (const word of sentence.split(/\s+/)) {
    if (current && current.length + 1 + word.length > maxChars) {
      parts.push(current);
      current = word;
    } else {
      current = current ? `${current} ${word}` : word;
    }
  }
  if (current) parts.push(current);
  return parts;
}

/** Splits English text into batches of whole sentences, each at most `maxChars` long when possible. */
export function chunkEnglish(text: string, maxChars = DEFAULT_MAX_CHARS): string[] {
  const sentences = (text.match(SENTENCE) ?? []).map((s) => s.trim()).filter(Boolean);

  const batches: string[] = [];
  let current = '';
  for (const sentence of sentences) {
    if (sentence.length > maxChars) {
      if (current) batches.push(current);
      current = '';
      batches.push(...packWords(sentence, maxChars));
    } else if (current && current.length + 1 + sentence.length > maxChars) {
      batches.push(current);
      current = sentence;
    } else {
      current = current ? `${current} ${sentence}` : sentence;
    }
  }
  if (current) batches.push(current);
  return batches;
}
