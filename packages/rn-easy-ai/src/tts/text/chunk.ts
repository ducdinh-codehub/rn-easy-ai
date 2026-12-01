// Split long Vietnamese text into phoneme-string batches that each fit Kokoro's token cap
// (MAX_TOKENS = 512, counted on phoneme ids AFTER g2p, incl. BOS/EOS). We split on sentence
// boundaries first (Kokoro resets prosody there, so seams are inaudible), greedily pack whole
// sentences together for the best prosody, and only sub-split a sentence that alone overflows.
//
// The English (executorch) path does NOT use this: that engine chunks internally in 128-token
// batches, so feeding it the whole paragraph already works.

import { phonemizeVietnamese } from './g2p.vi';
import { phonemesToIds } from './vocab';

// Below MAX_TOKENS (512) with headroom. phonemesToIds already includes the 2 BOS/EOS tokens.
const BUDGET_TOKENS = 500;

function tokenCount(phonemes: string): number {
  return phonemesToIds(phonemes).length;
}

// Split into sentence-ish units, keeping trailing terminators. Regex avoids lookbehind so it
// stays Hermes-safe: match runs of non-terminator chars followed by any trailing terminators.
//
// A "." between digits is a Vietnamese thousands separator ("1.000", "300.000"), NOT a sentence
// end — splitting there would shred the number ("1." + "000") before normalization can read it.
// We shield those dots with a placeholder across the split, then restore them so the intact
// number reaches normalizeVietnameseNumbers.
const DOT_GUARD = String.fromCharCode(0); // never present in real input, so restore is unambiguous
function splitSentences(text: string): string[] {
  const guarded = text.replace(/(\d)\.(?=\d)/g, `$1${DOT_GUARD}`);
  return (guarded.match(/[^.!?…;\n]+[.!?…;]*/g) ?? [])
    .map((s) => s.split(DOT_GUARD).join('.').trim())
    .filter(Boolean);
}

// Finer split for a unit that alone exceeds the budget: clauses first, then words, else itself.
function splitFiner(unit: string): string[] {
  const clauses = (unit.match(/[^,;:]+[,;:]*/g) ?? []).map((s) => s.trim()).filter(Boolean);
  if (clauses.length > 1) return clauses;
  const words = unit.split(/\s+/).filter(Boolean);
  return words.length > 1 ? words : [unit];
}

/**
 * Split Vietnamese text into phoneme-string batches, each within the model's token budget.
 * Returns an array ready to pass one-by-one to `synthesize()`.
 */
export function chunkVietnamese(text: string): string[] {
  return packUnits(splitSentences(text));
}

function packUnits(units: string[]): string[] {
  const batches: string[] = [];
  let cur = ''; // accumulated phonemes for the current batch
  const flush = () => {
    if (cur) batches.push(cur);
    cur = '';
  };

  for (const unit of units) {
    const ps = phonemizeVietnamese(unit).trim();
    if (!ps) continue;

    if (tokenCount(ps) > BUDGET_TOKENS) {
      // This unit alone overflows: emit what we have, then split it finer and recurse.
      flush();
      const finer = splitFiner(unit);
      // Base case guards against infinite recursion on an unsplittable oversize word.
      if (finer.length === 1 && finer[0] === unit) batches.push(ps);
      else batches.push(...packUnits(finer));
      continue;
    }

    const candidate = cur ? `${cur} ${ps}` : ps;
    if (tokenCount(candidate) > BUDGET_TOKENS) {
      flush();
      cur = ps;
    } else {
      cur = candidate;
    }
  }
  flush();
  return batches;
}
