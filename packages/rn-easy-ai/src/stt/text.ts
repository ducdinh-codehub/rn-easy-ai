import type { SttLanguage } from '../core/models';

/**
 * Zipformer models print uppercase words without punctuation. Lowercases them and
 * capitalizes the first letter (and the English pronoun "I").
 */
export function formatTranscript(raw: string, language: SttLanguage): string {
  const text = raw.trim().replace(/\s+/g, ' ').toLowerCase();
  if (!text) return '';
  const cased = language === 'en' ? text.replace(/\bi\b/g, 'I') : text;
  return cased.charAt(0).toUpperCase() + cased.slice(1);
}

/** Joins utterance texts into one transcript. */
export function joinTranscripts(texts: string[]): string {
  return texts.filter((t) => t.length > 0).join(' ');
}
