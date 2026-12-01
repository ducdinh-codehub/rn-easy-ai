// Catalog of every model the library knows how to download.
//
// URLs point at where each model is published today. To self-host (Hugging Face,
// Cloudflare R2, your own CDN), call `ModelManager.configure({ resolveUrl })` once at
// startup instead of editing this file.

export type ModelTask = 'speaker-id' | 'tts' | 'tts-voice';

export interface ModelFile {
  /** File name on the device, inside the model's folder. */
  name: string;
  url: string;
  /** Expected size, checked after download when present. */
  bytes?: number;
}

export interface ModelSpec {
  id: string;
  task: ModelTask;
  name: string;
  description: string;
  license: string;
  /** Approximate download size, for showing to users before they download. */
  sizeMb: number;
  files: ModelFile[];
}

const SHERPA_SPEAKER =
  'https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models';

// Speaker verification. Each model scores on its own scale, so each has its own
// default threshold. All are 0.5 for now: calibrate them before relying on `isMatch`.
const speakerModels: (ModelSpec & { threshold: number })[] = [
  {
    id: 'speaker-campplus-en',
    task: 'speaker-id',
    name: 'CAM++ (3D-Speaker)',
    description: 'English, VoxCeleb. Fast and small.',
    license: 'Apache-2.0',
    sizeMb: 28,
    threshold: 0.5,
    files: [{ name: 'model.onnx', url: `${SHERPA_SPEAKER}/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx` }],
  },
  {
    id: 'speaker-campplus-zh-en',
    task: 'speaker-id',
    name: 'CAM++ Advanced (3D-Speaker)',
    description: 'Chinese + English, multilingual training.',
    license: 'Apache-2.0',
    sizeMb: 26,
    threshold: 0.5,
    files: [
      { name: 'model.onnx', url: `${SHERPA_SPEAKER}/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx` },
    ],
  },
  {
    id: 'speaker-eres2net-en',
    task: 'speaker-id',
    name: 'ERes2Net (3D-Speaker)',
    description: 'English, VoxCeleb. Multi-scale features.',
    license: 'Apache-2.0',
    sizeMb: 25,
    threshold: 0.5,
    files: [{ name: 'model.onnx', url: `${SHERPA_SPEAKER}/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx` }],
  },
  {
    id: 'speaker-resnet34-en',
    task: 'speaker-id',
    name: 'ResNet34 (WeSpeaker)',
    description: 'English, VoxCeleb. Classic baseline.',
    license: 'Apache-2.0',
    sizeMb: 25,
    threshold: 0.5,
    files: [{ name: 'model.onnx', url: `${SHERPA_SPEAKER}/wespeaker_en_voxceleb_resnet34.onnx` }],
  },
  {
    id: 'speaker-titanet-small',
    task: 'speaker-id',
    name: 'TitaNet Small (NVIDIA NeMo)',
    description: 'English, NVIDIA NeMo.',
    license: 'CC-BY-4.0 (verify before redistributing)',
    sizeMb: 38,
    threshold: 0.5,
    files: [{ name: 'model.onnx', url: `${SHERPA_SPEAKER}/nemo_en_titanet_small.onnx` }],
  },
];

const KOKORO_VI = 'https://github.com/ducdinh-codehub/kokoro-vi-model/releases/download';

const kokoroModels: ModelSpec[] = [
  {
    id: 'kokoro-vi',
    task: 'tts',
    name: 'Kokoro Vietnamese',
    description: 'Full precision (FP32). Best quality.',
    license: 'Apache-2.0',
    sizeMb: 326,
    files: [{ name: 'model.onnx', url: `${KOKORO_VI}/v1/kokoro_vi.onnx` }],
  },
  {
    id: 'kokoro-vi-lite',
    task: 'tts',
    name: 'Kokoro Vietnamese Lite',
    description: '8-bit weights. About 3.5x smaller, same voices.',
    license: 'Apache-2.0',
    sizeMb: 92,
    files: [{ name: 'model.onnx', url: `${KOKORO_VI}/v2-lite/kokoro_vi_q8.onnx` }],
  },
];

export type Gender = 'male' | 'female';

export interface KokoroVoice {
  id: string;
  label: string;
  gender: Gender;
}

export const KOKORO_VI_VOICES: KokoroVoice[] = [
  { id: 'diem_trinh', label: 'Diễm Trinh', gender: 'female' },
  { id: 'mai_linh', label: 'Mai Linh', gender: 'female' },
  { id: 'mai_loan', label: 'Mai Loan', gender: 'female' },
  { id: 'my_yen', label: 'Mỹ Yến', gender: 'female' },
  { id: 'ngoc_huyen', label: 'Ngọc Huyền', gender: 'female' },
  { id: 'thuc_trinh', label: 'Thục Trinh', gender: 'female' },
  { id: 'hung_thinh', label: 'Hưng Thịnh', gender: 'male' },
  { id: 'manh_dung', label: 'Mạnh Dũng', gender: 'male' },
  { id: 'phat_tai', label: 'Phát Tài', gender: 'male' },
  { id: 'thanh_dat', label: 'Thành Đạt', gender: 'male' },
  { id: 'tuan_ngoc', label: 'Tuấn Ngọc', gender: 'male' },
  { id: 'duc_an', label: 'Đức An', gender: 'male' },
  { id: 'duc_duy', label: 'Đức Duy', gender: 'male' },
];

/**
 * Voice style packs are not published anywhere yet. Upload the `.f32` files from the TTS
 * project, then point this at them, or map the URL with `ModelManager.configure`.
 */
export const KOKORO_VI_VOICES_BASE_URL = 'https://models.example.com/kokoro-vi/voices';

const kokoroVoiceModels: ModelSpec[] = KOKORO_VI_VOICES.map((voice) => ({
  id: `kokoro-vi-voice-${voice.id}`,
  task: 'tts-voice',
  name: voice.label,
  description: `Kokoro Vietnamese voice (${voice.gender})`,
  license: 'Apache-2.0',
  sizeMb: 0.5,
  files: [{ name: 'voice.f32', url: `${KOKORO_VI_VOICES_BASE_URL}/${voice.id}.f32`, bytes: 522240 }],
}));

export const SPEAKER_MODELS = speakerModels;

export const BUILT_IN_MODELS: ModelSpec[] = [...speakerModels, ...kokoroModels, ...kokoroVoiceModels];
