// Whole-word, case-insensitive text substitution shared by the abbreviation and dictionary
// features. Both replace declared terms with a spoken form BEFORE phonemization.

const escapeRe = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
// Characters that count as "inside a word" for boundary detection (Latin + Vietnamese + digits).
const WORD = 'A-Za-zÀ-ỹĐđ0-9';

/**
 * Replace each `[term, spoken]` pair in `text`, whole-word and case-insensitive, longest term
 * first (so "TPHCM" wins over "TP"). Hermes lacks lookbehind, so we capture the preceding
 * boundary char and re-add it. Pairs with an empty term or spoken value are ignored.
 */
export function substituteWholeWords(text: string, pairs: [string, string][]): string {
  const sorted = pairs
    .filter(([term, spoken]) => term.trim() && spoken.trim())
    .sort((a, b) => b[0].length - a[0].length);
  let s = text;
  for (const [term, spoken] of sorted) {
    const re = new RegExp(`(^|[^${WORD}])(${escapeRe(term)})(?![${WORD}])`, 'gi');
    s = s.replace(re, (_m, pre) => `${pre}${spoken}`);
  }
  return s;
}
