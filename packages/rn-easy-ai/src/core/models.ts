// Catalog of every model the library knows how to download.
//
// URLs point at where each model is published today. To self-host (Hugging Face,
// Cloudflare R2, your own CDN), call `ModelManager.configure({ resolveUrl })` once at
// startup instead of editing this file.

export type ModelTask = 'speaker-id' | 'tts' | 'tts-voice' | 'llm' | 'object-detection' | 'stt' | 'vad';

export interface ModelFile {
  /** File name on the device, inside the model's folder. May include folders. */
  name: string;
  url: string;
  /** Expected size, checked after download when present. */
  bytes?: number;
  /** Expected MD5 hash (hex), checked after download when present. */
  md5?: string;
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
  /**
   * `cache` (default) may be cleared by the OS when storage is low, and the model is then
   * downloaded again. `persistent` is never cleared, so the model keeps working offline.
   * Both are excluded from iCloud and Google backups.
   */
  storage?: 'cache' | 'persistent';
}

const SHERPA_SPEAKER =
  'https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models';

// Speaker verification. Each model scores on its own scale, so each has its own
// default threshold. All are 0.8 for now: different speakers scored about 0.7 in our
// tests, so a lower default would accept the wrong person. Calibrate before relying
// on `isMatch`.
const speakerModels: (ModelSpec & { threshold: number })[] = [
  {
    id: 'speaker-campplus-en',
    task: 'speaker-id',
    name: 'CAM++ (3D-Speaker)',
    description: 'English, VoxCeleb. Fast and small.',
    license: 'Apache-2.0',
    sizeMb: 28,
    threshold: 0.8,
    files: [
      {
        name: 'model.onnx',
        url: `${SHERPA_SPEAKER}/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx`,
        bytes: 29596979,
        md5: '906b37ae1af35bdc98684245098ba50c',
      },
    ],
  },
  {
    id: 'speaker-campplus-zh-en',
    task: 'speaker-id',
    name: 'CAM++ Advanced (3D-Speaker)',
    description: 'Chinese + English, multilingual training.',
    license: 'Apache-2.0',
    sizeMb: 26,
    threshold: 0.8,
    files: [
      {
        name: 'model.onnx',
        url: `${SHERPA_SPEAKER}/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx`,
        bytes: 28281165,
        md5: '002859eb1eeff2931e639223f27ce5d1',
      },
    ],
  },
  {
    id: 'speaker-eres2net-en',
    task: 'speaker-id',
    name: 'ERes2Net (3D-Speaker)',
    description: 'English, VoxCeleb. Multi-scale features.',
    license: 'Apache-2.0',
    sizeMb: 25,
    threshold: 0.8,
    files: [
      {
        name: 'model.onnx',
        url: `${SHERPA_SPEAKER}/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx`,
        bytes: 26485264,
        md5: '7d859beea13e82a78d8cbb755e8ab894',
      },
    ],
  },
  {
    id: 'speaker-resnet34-en',
    task: 'speaker-id',
    name: 'ResNet34 (WeSpeaker)',
    description: 'English, VoxCeleb. Classic baseline.',
    license: 'Apache-2.0',
    sizeMb: 25,
    threshold: 0.8,
    files: [
      {
        name: 'model.onnx',
        url: `${SHERPA_SPEAKER}/wespeaker_en_voxceleb_resnet34.onnx`,
        bytes: 26534365,
        md5: '60cbdb97c0179adc49c695ba4ebd9341',
      },
    ],
  },
  {
    id: 'speaker-titanet-small',
    task: 'speaker-id',
    name: 'TitaNet Small (NVIDIA NeMo)',
    description: 'English, NVIDIA NeMo.',
    license: 'CC-BY-4.0 (verify before redistributing)',
    sizeMb: 38,
    threshold: 0.8,
    files: [
      {
        name: 'model.onnx',
        url: `${SHERPA_SPEAKER}/nemo_en_titanet_small.onnx`,
        bytes: 40257283,
        md5: '1c6458886b81bf694ebbfaf5d724a7f0',
      },
    ],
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
    files: [
      {
        name: 'model.onnx',
        url: `${KOKORO_VI}/v1/kokoro_vi.onnx`,
        bytes: 325731953,
        md5: 'de4cb03500c82c1c67b6b7c4d0cff650',
      },
    ],
  },
  {
    id: 'kokoro-vi-lite',
    task: 'tts',
    name: 'Kokoro Vietnamese Lite',
    description: '8-bit weights. About 3.5x smaller, same voices.',
    license: 'Apache-2.0',
    sizeMb: 92,
    files: [
      {
        name: 'model.onnx',
        url: `${KOKORO_VI}/v2-lite/kokoro_vi_q8.onnx`,
        bytes: 91779346,
        md5: '261def0aa88f076e58737461b3f223b3',
      },
    ],
  },
];

// Kokoro v1.0 (multi-language), 8-bit, from sherpa-onnx's Hugging Face mirror, pinned to a
// commit. Only the files English needs: the US and British lexicons, plus the small part of
// espeak-ng-data used to read words the lexicons don't have (names, numbers).
const KOKORO_EN = 'https://huggingface.co/csukuangfj/kokoro-int8-multi-lang-v1_0/resolve/57adb37fc0e8d4bd430cfc1b8f8c2294945b9af2';

const kokoroEnFiles: [name: string, bytes: number, md5: string][] = [
  ['model.int8.onnx', 114202993, '27deea4024bbbe13124aa55869bca863'],
  ['voices.bin', 28200960, '2e10724230d6b08507df86250a7e8e98'],
  ['tokens.txt', 687, 'c34199a38cf489acb794aa0cff8d0e77'],
  ['lexicon-us-en.txt', 5956885, '2a81179a24887b3e69006c34aea7c2be'],
  ['lexicon-gb-en.txt', 6366635, 'bbb55fa21681d2a54e6504eef9128bd8'],
  ['espeak-ng-data/en_dict', 166944, 'fef822674effb257485cbd546fd376dc'],
  ['espeak-ng-data/intonations', 2040, 'e38782c14ea20788748c34f2bbe0a2f7'],
  ['espeak-ng-data/phondata', 550424, '8db09d001656a81da4f55313bb287158'],
  ['espeak-ng-data/phonindex', 39074, '800850945e8d01111a01afb6085dea0a'],
  ['espeak-ng-data/phontab', 55796, '98f469cb1e939a1b89ae8dc88ba41a35'],
  ['espeak-ng-data/lang/gmw/en', 140, 'c7444f98f512429939f311ffa409dd82'],
  ['espeak-ng-data/lang/gmw/en-US', 257, 'cced3100d67fa3d2dcd5bff252e57d29'],
];

const kokoroEnModel: ModelSpec = {
  id: 'kokoro-en',
  task: 'tts',
  name: 'Kokoro English',
  description: '8-bit. American and British English, 28 voices.',
  license: 'Apache-2.0',
  sizeMb: 149,
  files: kokoroEnFiles.map(([name, bytes, md5]) => ({ name, url: `${KOKORO_EN}/${name}`, bytes, md5 })),
};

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

export const KOKORO_VI_VOICES_BASE_URL = `${KOKORO_VI}/voices-v1`;

// MD5 of each voice file in the voices-v1 release, checked after download.
const VOICE_MD5: Record<string, string> = {
  diem_trinh: 'c79613b605a5500c7f72daa79346ba03',
  duc_an: '19945b19ac7e71bce636cffb7424deb0',
  duc_duy: '7ccab75440149153709440b14152cf91',
  hung_thinh: '5783520cfa1bef7791a299dc09ed6ef1',
  mai_linh: '1e1f97011eb8a81e3fb9ed2e717bd1cb',
  mai_loan: '280bd7d3cf94be3a0a383d5e363b79dc',
  manh_dung: '25adb857e86508e1c8b07737d7d8376d',
  my_yen: 'bc4c014ad7899132c98e9c18333f846f',
  ngoc_huyen: '9522ef626d6c6b1870f76e55a55a9358',
  phat_tai: 'ddf67496b590e9fe0691d69a9426a2ec',
  thanh_dat: 'd6ff142387a3908c414bb5a9839266d1',
  thuc_trinh: 'ab5bbd22ab827a4d8767916e765b1864',
  tuan_ngoc: 'e0fe01fc366f3cb3ba534241dfcc9e8c',
};

const kokoroVoiceModels: ModelSpec[] = KOKORO_VI_VOICES.map((voice) => ({
  id: `kokoro-vi-voice-${voice.id}`,
  task: 'tts-voice',
  name: voice.label,
  description: `Kokoro Vietnamese voice (${voice.gender})`,
  license: 'Apache-2.0',
  sizeMb: 0.5,
  files: [
    {
      name: 'voice.f32',
      url: `${KOKORO_VI_VOICES_BASE_URL}/${voice.id}.f32`,
      bytes: 522240,
      md5: VOICE_MD5[voice.id],
    },
  ],
}));

export interface LlmModelSpec extends ModelSpec {
  /** Memory the model needs once loaded (weights, KV cache for 2048 tokens, buffers). */
  ramMb: number;
  /** Smallest device RAM this model is recommended for. */
  minDeviceRamGb: number;
}

// Official Qwen GGUF builds, pinned to a commit so the files can never change under us.
const QWEN = 'https://huggingface.co/Qwen';

const llmModels: LlmModelSpec[] = [
  {
    id: 'qwen2.5-0.5b',
    task: 'llm',
    name: 'Qwen2.5 0.5B Instruct',
    description: 'Lite. Short answers, classification, extraction. Runs on most phones.',
    license: 'Apache-2.0',
    sizeMb: 491,
    ramMb: 900,
    minDeviceRamGb: 3,
    storage: 'persistent',
    files: [
      {
        name: 'model.gguf',
        url: `${QWEN}/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf`,
        bytes: 491400032,
        md5: 'a24e22d4ea0d9a6b3efd57936ecb127b',
      },
    ],
  },
  {
    id: 'qwen2.5-1.5b',
    task: 'llm',
    name: 'Qwen2.5 1.5B Instruct',
    description: 'Standard. Better Vietnamese for chat, summaries and rewriting.',
    license: 'Apache-2.0',
    sizeMb: 1117,
    ramMb: 1800,
    minDeviceRamGb: 6,
    storage: 'persistent',
    files: [
      {
        name: 'model.gguf',
        url: `${QWEN}/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf`,
        bytes: 1117320736,
        md5: '8e5111fdbc5c150920d368ff802c4b5a',
      },
    ],
  },
];

export interface DetectionModelSpec extends ModelSpec {
  /** Side of the square image the model takes, in pixels. */
  inputSize: number;
}

// Exported by scripts/models/convert_dfine_onnx.py and published as releases of
// ducdinh-codehub/rn-easy-ai-models.
const DETECTION = 'https://github.com/ducdinh-codehub/rn-easy-ai-models/releases/download';

const detectionModels: DetectionModelSpec[] = [
  {
    id: 'dfine-n-coco',
    task: 'object-detection',
    name: 'D-FINE-N',
    description: '80 everyday object classes (COCO). Small and fast.',
    license: 'Apache-2.0',
    sizeMb: 16,
    inputSize: 640,
    files: [
      {
        name: 'model.onnx',
        url: `${DETECTION}/dfine-n-coco/dfine_n_coco.onnx`,
        bytes: 15536136,
        md5: '3fb5beef1cd5e54bf76754e68e1d1d46',
      },
    ],
  },
];

export type SttLanguage = 'vi' | 'en';

export interface SttModelSpec extends ModelSpec {
  language: SttLanguage;
  /** File names of the transducer parts inside the model's folder. */
  encoder: string;
  decoder: string;
  joiner: string;
}

// Non-streaming Zipformer transducers from sherpa-onnx's Hugging Face mirrors, pinned to
// a commit. They output uppercase text without punctuation; SpeechToText fixes the casing.
const ZIPFORMER_VI =
  'https://huggingface.co/csukuangfj/sherpa-onnx-zipformer-vi-int8-2025-04-20/resolve/b2745a435379992ad3f299635468db0c34918e1e';
const ZIPFORMER_EN =
  'https://huggingface.co/csukuangfj/sherpa-onnx-zipformer-en-2023-06-26/resolve/11a70a47ec5fd969c17b8d0818681d222a147781';

const sttModels: SttModelSpec[] = [
  {
    id: 'stt-zipformer-vi',
    task: 'stt',
    language: 'vi',
    name: 'Zipformer Vietnamese',
    description: 'Vietnamese speech-to-text, 8-bit.',
    license: 'Apache-2.0',
    sizeMb: 77,
    encoder: 'encoder.int8.onnx',
    decoder: 'decoder.onnx',
    joiner: 'joiner.int8.onnx',
    files: [
      { name: 'encoder.int8.onnx', url: `${ZIPFORMER_VI}/encoder-epoch-12-avg-8.int8.onnx`, bytes: 70876129, md5: '680412a3fd784c08e4623ff6dfac3eb6' },
      { name: 'decoder.onnx', url: `${ZIPFORMER_VI}/decoder-epoch-12-avg-8.onnx`, bytes: 5165084, md5: '1dc40d39f715ea4329dec68cc0915944' },
      { name: 'joiner.int8.onnx', url: `${ZIPFORMER_VI}/joiner-epoch-12-avg-8.int8.onnx`, bytes: 1033417, md5: 'dda1e9ba2b0d87537de2ad8379aa2752' },
      { name: 'tokens.txt', url: `${ZIPFORMER_VI}/tokens.txt`, bytes: 25847, md5: '759677eb67f5dee031ebc5c90d69a50e' },
    ],
  },
  {
    id: 'stt-zipformer-en',
    task: 'stt',
    language: 'en',
    name: 'Zipformer English',
    description: 'English speech-to-text (LibriSpeech), 8-bit.',
    license: 'Apache-2.0',
    sizeMb: 70,
    encoder: 'encoder.int8.onnx',
    decoder: 'decoder.int8.onnx',
    joiner: 'joiner.int8.onnx',
    files: [
      { name: 'encoder.int8.onnx', url: `${ZIPFORMER_EN}/encoder-epoch-99-avg-1.int8.onnx`, bytes: 68778564, md5: '6995ff3b19d74707a0e2c07ace833566' },
      { name: 'decoder.int8.onnx', url: `${ZIPFORMER_EN}/decoder-epoch-99-avg-1.int8.onnx`, bytes: 1307236, md5: 'e62f75ee01d770dffa138a9444380013' },
      { name: 'joiner.int8.onnx', url: `${ZIPFORMER_EN}/joiner-epoch-99-avg-1.int8.onnx`, bytes: 259335, md5: '3cb6b1b67bd576835bce70c91b2f858e' },
      { name: 'tokens.txt', url: `${ZIPFORMER_EN}/tokens.txt`, bytes: 5048, md5: '1f0910eef8d4c3cd919da96e75bf940c' },
    ],
  },
];

// Silero VAD, used to split long recordings and live audio into utterances.
const vadModel: ModelSpec = {
  id: 'vad-silero',
  task: 'vad',
  name: 'Silero VAD',
  description: 'Voice activity detection.',
  license: 'MIT',
  sizeMb: 0.6,
  files: [
    {
      name: 'silero_vad.onnx',
      url: 'https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx',
      bytes: 643854,
      md5: 'd486e9c504c9034316d53a9f4e0eee2e',
    },
  ],
};

export const SPEAKER_MODELS = speakerModels;
export const LLM_MODELS = llmModels;
export const DETECTION_MODELS = detectionModels;
export const STT_MODELS = sttModels;
export const VAD_MODEL = vadModel;

export const BUILT_IN_MODELS: ModelSpec[] = [
  ...speakerModels,
  ...kokoroModels,
  kokoroEnModel,
  ...kokoroVoiceModels,
  ...llmModels,
  ...detectionModels,
  ...sttModels,
  vadModel,
];
