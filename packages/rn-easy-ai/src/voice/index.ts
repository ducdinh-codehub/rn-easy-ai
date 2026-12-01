export {
  SpeakerVerifier,
  averageEmbeddings,
  cosineSimilarity,
  resample,
  type AudioInput,
  type LoadSpeakerOptions,
  type SpeakerModelId,
  type VerifyResult,
  type Voiceprint,
} from './speakerVerifier';
export { analyzeVoice, type Intonation, type Tone, type VoiceAnalysis } from './analysis';
export { readWav, decodeWav, encodeWav, type PcmAudio } from '../core/wav';
