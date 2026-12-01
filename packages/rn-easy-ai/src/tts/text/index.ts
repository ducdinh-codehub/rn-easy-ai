// Vietnamese text front-end. Pure TypeScript: usable without loading any model.
export { normalizeVietnameseNumbers } from './normalize.vi';
export { phonemizeVietnamese } from './g2p.vi';
export { chunkVietnamese } from './chunk';
export { substituteWholeWords } from './substitute';
export { phonemesToIds, MAX_TOKENS, SAMPLE_RATE as KOKORO_SAMPLE_RATE } from './vocab';
