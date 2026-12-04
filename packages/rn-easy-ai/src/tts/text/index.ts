// Text front-end (Vietnamese, plus English sentence splitting). Pure TypeScript: usable without loading any model.
export { normalizeVietnameseNumbers } from './normalize.vi';
export { phonemizeVietnamese } from './g2p.vi';
export { chunkVietnamese } from './chunk';
export { chunkEnglish } from './chunk.en';
export { substituteWholeWords } from './substitute';
export { phonemesToIds, MAX_TOKENS, SAMPLE_RATE as KOKORO_SAMPLE_RATE } from './vocab';
