> 🚀 Starting a new React Native app? Try [create-dda-stack](https://www.npmjs.com/package/create-dda-stack): Expo, React Native CLI or a superapp (host + mini-apps) in one command: `npx create-dda-stack`.

# rn-easy-ai

**On-device AI for React Native.** Speak Vietnamese and English text out loud, turn speech into text, recognize who is speaking,
and run your own ONNX models, all on the phone. No server, no API key, works offline.

- 🗣️ **Vietnamese text-to-speech** with 13 natural voices (Kokoro)
- 🇬🇧 **English text-to-speech** with 28 American and British voices (Kokoro)
- 🎙️ **Speech-to-text** in Vietnamese and English, from a file or live from the microphone (Zipformer)
- 🔐 **Speaker verification**: check whether a voice belongs to an enrolled person
- 📈 **Voice analysis**: pitch, tone, intonation and loudness
- 📦 **Object detection**: find people, cars, animals and 70+ other everyday objects, in photos or live from the camera (D-FINE)
- 🪪 **Vietnamese OCR**: read text from ID cards and documents
- 💬 **Local LLM chat**: a small Vietnamese-capable model (Qwen2.5) that runs offline on the phone
- 🧠 **Run any ONNX model** with a few lines of code

---

## Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start: your first spoken sentence](#quick-start-your-first-spoken-sentence)
- [Text-to-speech](#text-to-speech)
- [Speech-to-text](#speech-to-text)
- [Speaker verification](#speaker-verification)
- [Voice analysis](#voice-analysis)
- [Object detection](#object-detection)
- [Vietnamese OCR](#vietnamese-ocr)
- [Local LLM (chat)](#local-llm-chat)
- [Run your own ONNX model](#run-your-own-onnx-model)
- [Models](#models)
- [Managing models](#managing-models)
- [Troubleshooting](#troubleshooting)
- [How it works](#how-it-works)
- [License](#license)

---

## Requirements

| | Minimum |
|---|---|
| React Native | 0.78 (New Architecture) |
| iOS | 15.1 |
| Android | API 24 (Android 7.0) |
| Expo | Development build. **Expo Go does not work**, because this library contains native code |

---

## Installation

### Expo projects

```sh
npx expo install rn-easy-ai react-native-nitro-modules expo-file-system
npx expo prebuild
```

Then build and run the app:

```sh
npx expo run:ios
npx expo run:android
```

### Bare React Native projects

This library uses `expo-file-system`, so install Expo modules first:

```sh
npx install-expo-modules@latest
npm install rn-easy-ai react-native-nitro-modules expo-file-system
cd ios && pod install
```

### What happens on the first build

The first `pod install` or Gradle build downloads the AI runtime (about 45 MB per platform)
and caches it in `~/.cache/rn-easy-ai`. Later builds reuse the cache, so only the first one
is slow.

---

## Quick start: your first spoken sentence

This example makes the phone say "Xin chào Việt Nam" in the voice of **Mai Linh**.

### 1. Install an audio player

The library creates audio. To play it, use any player that accepts a WAV file, for example
`expo-audio`:

```sh
npx expo install expo-audio
```

### 2. Speak

```tsx
import { setAudioModeAsync, useAudioPlayer } from 'expo-audio';
import { useEffect, useState } from 'react';
import { Alert, Button, Text, View } from 'react-native';
import { KokoroVietnamese, saveWav } from 'rn-easy-ai';

export default function App() {
  const [status, setStatus] = useState<string | null>(null);
  const player = useAudioPlayer(null);

  // iOS: play even when the silent switch is on.
  useEffect(() => {
    setAudioModeAsync({ playsInSilentMode: true });
  }, []);

  const speak = async () => {
    try {
      setStatus('Loading model…');
      // Downloads the speech model (92 MB) the first time, then loads it from storage.
      const tts = await KokoroVietnamese.load({
        // p.fraction goes from 0 to 1, or is -1 when the server doesn't report a size.
        onProgress: (p) =>
          setStatus(p.fraction >= 0 ? `Downloading model: ${Math.round(p.fraction * 100)}%` : 'Downloading model…'),
      });
      setStatus('Synthesizing…');
      // Downloads the Mai Linh voice (0.5 MB) the first time it is used.
      const audio = await tts.synthesize('Xin chào Việt Nam!', { voice: 'mai_linh' });
      tts.dispose();

      // Load the new file into the player directly: setting state and calling play()
      // in the same tick would play the old (empty) source.
      player.replace({ uri: saveWav(audio) });
      player.play();
      setStatus(null);
    } catch (e) {
      setStatus(null);
      Alert.alert('Speak failed', e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <View style={{ flex: 1, justifyContent: 'center' }}>
      <Button title="Speak" onPress={speak} />
      <Text>{status}</Text>
    </View>
  );
}
```

That's it. Everything after the first download of the model and voice works offline.

---

## Text-to-speech

### Load the model

```ts
import { KokoroVietnamese } from 'rn-easy-ai';

const tts = await KokoroVietnamese.load({
  model: 'kokoro-vi-lite',
  onProgress: (p) => {
    // p.fraction goes from 0 to 1. It is -1 when the server doesn't report a size.
    if (p.fraction >= 0) console.log(`Downloading: ${Math.round(p.fraction * 100)}%`);
  },
});
```

`onProgress` is only called while downloading: once the model is on the device, `load()`
skips it. Every `load()` in this library takes the same `onProgress` option.

| Model | Size | When to use |
|---|---|---|
| `kokoro-vi-lite` (default) | 92 MB | Most apps. Same voices, much smaller |
| `kokoro-vi` | 326 MB | Best audio quality |

Load the model once and reuse it. Call `tts.dispose()` when you no longer need it to free
memory.

### Turn text into speech

```ts
const audio = await tts.synthesize('Hôm nay là ngày 2/9/2025, nhiệt độ 30°C.', {
  voice: 'mai_linh',
});
```

`audio` is `{ samples: Float32Array, sampleRate: 24000 }`. Use `saveWav(audio)` to get a
`file://` URI you can play.

**Options**

| Option | Description | Default |
|---|---|---|
| `voice` | Voice id (required, see the table below) | |
| `speed` | Speaking speed. `1` is normal, `1.2` is faster | `1` |
| `substitutions` | Words to replace before speaking, e.g. `[['TPHCM', 'thành phố Hồ Chí Minh']]` | none |
| `sentenceGapMs` | Pause between sentences, in milliseconds | |
| `onChunk` | Called with each sentence as soon as it is ready, so you can start playing before the whole text is done | |

Numbers, dates, times, units, percentages and Roman numerals are read the Vietnamese way
automatically. Long text is split into sentences for you.

### Voices

| Female | Male |
|---|---|
| `diem_trinh` (Diễm Trinh) | `hung_thinh` (Hưng Thịnh) |
| `mai_linh` (Mai Linh) | `manh_dung` (Mạnh Dũng) |
| `mai_loan` (Mai Loan) | `phat_tai` (Phát Tài) |
| `my_yen` (Mỹ Yến) | `thanh_dat` (Thành Đạt) |
| `ngoc_huyen` (Ngọc Huyền) | `tuan_ngoc` (Tuấn Ngọc) |
| `thuc_trinh` (Thục Trinh) | `duc_an` (Đức An) |
| | `duc_duy` (Đức Duy) |

The full list is also available in code as `KokoroVietnamese.voices`.

Each voice is a 0.5 MB file that downloads automatically the first time you use it. To
download voices ahead of time, see [Managing models](#managing-models).

### English

`KokoroEnglish` speaks American or British English with 28 voices. It downloads one 149 MB
model the first time, then works offline.

```ts
import { KokoroEnglish, saveWav } from 'rn-easy-ai/tts';

const tts = await KokoroEnglish.load({
  accent: 'us', // or 'gb'
  onProgress: (p) => setProgress(p.fraction), // 0 to 1, or -1 when the size is unknown
});
const audio = await tts.synthesize('Hello! It is 5:30 pm and 75% done.', { voice: 'af_heart' });
player.replace({ uri: saveWav(audio) }); // player from expo-audio's useAudioPlayer(null)
player.play();
```

Options are the same as for Vietnamese (`speed`, `substitutions`, `sentenceGapMs`,
`onChunk`), and `voice` is optional. Numbers, names and uncommon words are read correctly.
Long text is split into sentences for you.

| Accent | Female | Male |
|---|---|---|
| American (`us`) | `af_heart` (default), `af_bella`, `af_nicole`, `af_sarah`, `af_sky`, `af_alloy`, `af_aoede`, `af_jessica`, `af_kore`, `af_nova`, `af_river` | `am_michael`, `am_adam`, `am_echo`, `am_eric`, `am_fenrir`, `am_liam`, `am_onyx`, `am_puck`, `am_santa` |
| British (`gb`) | `bf_emma` (default), `bf_alice`, `bf_isabella`, `bf_lily` | `bm_george`, `bm_daniel`, `bm_fable`, `bm_lewis` |

The accent is chosen when loading: use voices with the same accent for the best result. The
full list is also available in code as `KokoroEnglish.voices`.

### Text tools (no model needed)

```ts
import { normalizeVietnameseNumbers, phonemizeVietnamese, chunkVietnamese } from 'rn-easy-ai/tts';

normalizeVietnameseNumbers('ngày 2/9/2025, 30°C');
// → 'ngày hai tháng chín năm hai nghìn không trăm hai mươi lăm, ba mươi độ xê'

phonemizeVietnamese('Xin chào'); // → 'sˈin ʧˈaː↘w' (pronunciation symbols)
chunkVietnamese(longText);       // pronunciation split into model-sized batches
```

Useful for showing users how a text will be read, or for feeding
`tts.synthesizePhonemes(batch, voice)` yourself.

### Piper voices

You can also use [Piper](https://github.com/rhasspy/piper) voices in the sherpa-onnx format.
Download and extract the voice folder yourself (automatic download is not built in yet):

```ts
import { PiperVoice } from 'rn-easy-ai/tts';

// The folder contains <voice>.onnx, tokens.txt and espeak-ng-data/
const piper = await PiperVoice.load({ dir: voiceFolderUri });
const audio = await piper.synthesize('Xin chào', { speed: 1 });
```

---

## Speech-to-text

Turn Vietnamese or English speech into text. Runs offline on the phone.

### Transcribe a recording

```ts
import { SpeechToText } from 'rn-easy-ai/stt';

// 'vi' or 'en'. Downloads the model (about 75 MB) the first time only.
const stt = await SpeechToText.load('vi', {
  onProgress: (p) => setProgress(p.fraction),
});

const { text } = await stt.transcribe(wavUri);
// "Xin chào Việt Nam"
```

The input can be a 16-bit WAV file URI or decoded audio (`{ samples, sampleRate }`), at any
sample rate. Recordings longer than 30 seconds are split at pauses automatically, and
`segments` tells you when each sentence was said:

```ts
const { segments } = await stt.transcribe(longWavUri);
// [{ text: 'Xin chào', start: 0.4, end: 1.6 }, ...]   (times in seconds)
```

### Live from the microphone

Create a session and feed it audio as it is recorded. Each sentence is returned as soon as the
speaker pauses. This example uses `useAudioStream` from `expo-audio` (58 or newer):

```tsx
import { requestRecordingPermissionsAsync, setAudioModeAsync, useAudioStream } from 'expo-audio';
import { useRef, useState } from 'react';
import { SpeechToText, type SttSession } from 'rn-easy-ai/stt';

function Dictation({ stt }: { stt: SpeechToText }) {
  const [text, setText] = useState('');
  const session = useRef<SttSession | null>(null);

  const { stream, isStreaming } = useAudioStream({
    sampleRate: 16000,
    channels: 1,
    encoding: 'float32',
    onBuffer: (b) => session.current?.feed(new Float32Array(b.data), b.sampleRate),
  });

  const start = async () => {
    await requestRecordingPermissionsAsync();
    await setAudioModeAsync({ allowsRecording: true });
    session.current = await stt.createSession({
      onResult: (s) => setText((t) => `${t} ${s.text}`.trim()),
    });
    await stream.start();
  };

  const stop = async () => {
    stream.stop();
    await session.current?.stop(); // transcribes the last sentence
    session.current = null;
  };

  // ...render a button that calls start() / stop(), and {text}
}
```

Add a microphone permission message to your app: `NSMicrophoneUsageDescription` in
`Info.plist`, or `microphonePermission` in the `expo-audio` config plugin.

### Good to know

- The output has **no punctuation**. The library fixes the casing ("Xin chào", not "XIN CHÀO").
- Call `stt.dispose()` when you are done to free the memory.
- On an iPhone 14 Pro Max, loading takes under 1 second and a 50-second recording is
  transcribed in about 0.6 seconds.

| Language | Model id | Size |
|---|---|---|
| Vietnamese | `stt-zipformer-vi` | 77 MB |
| English | `stt-zipformer-en` | 70 MB |

Both also download a small voice detector (`vad-silero`, 0.6 MB) that finds the pauses.

---

## Speaker verification

Check whether a recording comes from a person who enrolled before. Typical uses: voice login
and confirming identity during eKYC.

```ts
import { SpeakerVerifier } from 'rn-easy-ai/voice';

const verifier = await SpeakerVerifier.load('speaker-campplus-en', {
  onProgress: (p) => setProgress(p.fraction), // 28 MB, downloaded the first time only
});

// 1. Enroll: record the person 2 to 3 times, about 4 seconds each.
const voiceprint = await verifier.enroll([wavUri1, wavUri2, wavUri3]);

// 2. Later: verify a new recording against the saved voiceprint.
const { isMatch, score } = await verifier.verify(newWavUri, voiceprint);
```

Recordings can be WAV file URIs or decoded audio (`{ samples, sampleRate }`).

> ⚠️ **Set your own threshold before going live.** `score` runs from -1 to 1, and higher
> means more likely the same person. The default threshold is `0.8`, because two *different*
> voices scored about 0.7 in our tests. It is not calibrated yet: it may still reject some
> real users, or accept someone else. Record real users, look at the scores, and pick a value:
>
> ```ts
> const verifier = await SpeakerVerifier.load('speaker-campplus-en', { threshold: 0.85 });
> ```

> 🔒 **A voiceprint is biometric data.** Store it in secure storage (iOS Keychain / Android
> Keystore, e.g. with `expo-secure-store`), never in plain storage.

**Available models**

| Model | Size | Notes |
|---|---|---|
| `speaker-campplus-en` | 28 MB | Recommended. Fast and small |
| `speaker-campplus-zh-en` | 26 MB | Trained on Chinese and English |
| `speaker-eres2net-en` | 25 MB | |
| `speaker-resnet34-en` | 25 MB | WeSpeaker baseline |
| `speaker-titanet-small` | 38 MB | NVIDIA NeMo. CC-BY-4.0: check its terms first |

---

## Voice analysis

Measure how a person speaks. No model download needed.

```ts
import { analyzeVoice, readWav } from 'rn-easy-ai/voice';

const result = analyzeVoice(await readWav(wavUri));

if (result) {
  result.pitchHz;     // e.g. 210
  result.tone;        // 'Deep' | 'Medium' | 'High'
  result.intonation;  // how much the pitch moves
  result.loudnessDb;  // average loudness (0 is the loudest possible)
  result.contour;     // pitch over time, for drawing a graph
}
```

`analyzeVoice` returns `null` when the clip contains no voice.

---

## Object detection

Find objects: people, cars, animals, food, furniture and more (the 80
[COCO](https://cocodataset.org) classes, listed in `COCO_LABELS`). Each result has a label,
a score from 0 to 1, and a box in pixels.

Pick what fits your app. Nothing opens the camera unless you render the camera component.

| You have… | Use | Camera | Platforms |
|---|---|---|---|
| A photo file (gallery, download, upload) | [`detector.detect(uri)`](#photos) | Not needed | iOS, Android |
| Nothing yet, and want live detection | [`<ObjectDetectionCamera />`](#real-time-camera) | Ours | iOS (Android coming) |
| Your own camera or frames (e.g. VisionCamera) | [`detector.detectPixels(buffer, info)`](#your-own-camera-frames) | Yours | iOS, Android |

All three use the same model, downloaded once (16 MB) the first time.

### Photos

```tsx
import { ObjectDetector } from 'rn-easy-ai/vision';

// Downloads the model (16 MB) the first time, then loads it from storage.
const detector = await ObjectDetector.load('dfine-n-coco', {
  onProgress: (p) => console.log(`Downloading: ${Math.round(p.fraction * 100)}%`),
});

const objects = await detector.detect(photoUri, { threshold: 0.5 });
// For a photo of two cats on a couch:
// [
//   { label: 'cat', labelId: 15, score: 0.96, box: { x: 12, y: 55, width: 304, height: 416 } },
//   { label: 'cat', labelId: 15, score: 0.93, box: { x: 340, y: 26, width: 300, height: 346 } },
//   { label: 'remote', labelId: 65, score: 0.92, box: { x: 40, y: 73, width: 136, height: 45 } },
//   ...
// ]

detector.dispose();
```

- `photoUri` is a local JPEG, PNG or BMP file (`file://` or a path). Copy `content://` or
  `ph://` images from a photo picker to a file first.
- Boxes are in pixels of the upright photo. EXIF rotation from the camera is already applied.
- `threshold` (default 0.5) drops weak results. `labels: ['person', 'car']` keeps only those
  classes, and `maxResults` limits how many come back.
- Load the detector once and reuse it. Pass `providers: ['coreml']` (iOS) or `['nnapi']`
  (Android) to `load` to try the phone's neural hardware; CPU is the fallback.
- No camera permission is needed.

### Real-time camera

`ObjectDetectionCamera` is a camera preview that finds objects live. The camera, the model
and the boxes all run natively; your JS only receives the results, about 10 times a second.
**iOS only for now.**

1. Add the camera permission text (the app crashes without it):

   ```json
   // Expo: app.json
   { "expo": { "ios": { "infoPlist": {
     "NSCameraUsageDescription": "The camera is used to find objects in real time."
   } } } }
   ```

   In a bare React Native app, add the same `NSCameraUsageDescription` key to
   `ios/<YourApp>/Info.plist`.

2. Rebuild the app (`npx expo run:ios`, or `pod install` then `npx react-native run-ios`).

3. Render it:

   ```tsx
   import { useIsFocused } from '@react-navigation/native';
   import { ObjectDetectionCamera } from 'rn-easy-ai/vision';

   function LiveScreen() {
     const isFocused = useIsFocused();
     const [label, setLabel] = useState('');
     return (
       <View style={{ flex: 1 }}>
         <ObjectDetectionCamera
           style={StyleSheet.absoluteFill}
           isActive={isFocused}                                   // stop the camera on other screens
           maxResults={1}                                         // only the best object
           region={{ x: 0.15, y: 0.3, width: 0.7, height: 0.4 }} // only look inside this box
           onDetections={({ objects, fps }) => setLabel(objects[0]?.label ?? '')}
           onError={(message) => console.warn(message)}
         />
         <Text style={{ position: 'absolute', bottom: 40, alignSelf: 'center', color: 'white' }}>
           {label}
         </Text>
       </View>
     );
   }
   ```

The first time, it downloads the model (see `onModelProgress`) and asks for camera
permission. `onDetections` receives `{ objects, fps, inferenceMs, frameWidth, frameHeight }`;
each object has `label`, `labelId`, `score` and a `box` in pixels of the upright camera frame.

| Prop | Default | |
|---|---|---|
| `model` | `'dfine-n-coco'` | Detection model |
| `threshold` | `0.5` | Minimum score |
| `maxResults` | `20` | `1` keeps only the most confident object |
| `region` | whole view | Rectangle to search in, as fractions (0-1) of the view. The model sees only this part at full resolution, so small objects there are found better. It is outlined on screen and the rest is dimmed |
| `showBoxes` | `true` | Draw boxes and labels over the preview |
| `facing` | `'back'` | `'front'` for the selfie camera |
| `isActive` | `true` | `false` stops the camera, e.g. when the screen is not visible |
| `onDetections`, `onModelProgress`, `onError` | | Results, first-time download progress, and problems such as a denied permission |

While the model is busy with one frame, newer frames replace older ones, so the preview
stays smooth even when detection runs at fewer frames per second than the camera.

### Your own camera frames

If your app already has a camera (for example
[VisionCamera](https://github.com/mrousavy/react-native-vision-camera)) or another source of
frames, pass the raw pixels to `detectPixels`. It runs synchronously on the calling thread:

```ts
const objects = detector.detectPixels(frameBuffer, {
  width: 1280,
  height: 720,
  bytesPerRow: 5120,
  format: 'bgra',   // 'rgb', 'rgba' or 'bgra'
  rotation: 90,     // degrees to turn the frame clockwise to make it upright
});
```

See `pixelsToTensor` under [Images as input](#images-as-input) for the pixel formats.

### Detection model

[D-FINE](https://github.com/Peterande/D-FINE)-N (Apache-2.0): 4 million parameters, 42.8 AP on
COCO, about 50 ms per image on a laptop CPU. It is exported to ONNX by
`scripts/models/convert_dfine_onnx.py`, which checks it against the original PyTorch model.

---

## Vietnamese OCR

Read printed Vietnamese text, with all its accents, from a photo: ID cards (CCCD), forms,
receipts. Built for eKYC.

You run the OCR model with [`loadOnnxModel`](#run-your-own-onnx-model), as shown below.

### The model

| | |
|---|---|
| Model | [EasyOCR](https://github.com/JaidedAI/EasyOCR) `latin_g2` text recognizer (Apache-2.0) |
| Reads | Vietnamese with full diacritics, plus English and other Latin-script languages, digits and punctuation (351 characters) |
| Size | 15.4 MB, one file for any line length |
| Accuracy check | Gives the same result as the original PyTorch model on ONNX Runtime 1.27.0 (same character at every position) |

It reads **one line of text at a time**. It does not find where the lines are in a photo,
so you crop each line first (on an ID card, the field positions are fixed).

### Get the model

Convert the model yourself (needs [uv](https://docs.astral.sh/uv/)). This clones the repo,
downloads the official weights, exports them to ONNX and checks the result against PyTorch:

```sh
git clone https://github.com/ducdinh-codehub/rn-easy-ai.git && cd rn-easy-ai
uv run scripts/models/convert_easyocr_onnx.py
# → models-out/easyocr-latin-g2/easyocr_latin_g2.onnx and charset.json
```

### Read a line of text

Add both files to your app, then:

```ts
import { loadOnnxModel, tensor, asFloat32 } from 'rn-easy-ai';
import charset from './charset.json';

const ocr = await loadOnnxModel(modelUri);

// `pixels`: one cropped text line, grayscale, 64 px high, values 0..255.
// Keep the line's real proportions (don't squeeze it); make the width a multiple of 4.
function readLine(pixels: Float32Array, width: number): string {
  const x = pixels.map((v) => (v / 255 - 0.5) / 0.5);
  const [result] = ocr.runSync([tensor('x', 'float32', x, [1, 1, 64, width])]);
  const logits = asFloat32(result!);

  // Pick the best character at each step, skip blanks (class 0) and repeats.
  const classes = charset.length + 1;
  let text = '';
  let previous = 0;
  for (let step = 0; step < logits.length / classes; step++) {
    let best = 0;
    for (let c = 1; c < classes; c++) {
      if (logits[step * classes + c]! > logits[step * classes + best]!) best = c;
    }
    if (best !== 0 && best !== previous) text += charset[best - 1];
    previous = best;
  }
  return text;
}
```

**Tips for good results**

- **Don't squeeze the line.** Resize it to 64 px high and let the width follow (about
  `64 × width ÷ height`). Squeezing a long line into a narrow image makes the text unreadable.
- Pad the right side by repeating the last column of pixels, not with white or black.
- Several lines can be read in one call by stacking them: shape `[lines, 1, 64, width]`.

### Roadmap

- `TextRecognizer` in `rn-easy-ai/ocr` that takes an image URI and returns the text
- Automatic model download
- A smaller model file
- Text detection, to find lines in any photo, not just ID cards

---

## Local LLM (chat)

A small chat model that runs fully on the phone and understands Vietnamese. It needs the
network once, to download the model. After that it works offline.

It is opt-in: install [llama.rn](https://github.com/mybigday/llama.rn) next to rn-easy-ai.
Apps that don't import `rn-easy-ai/llm` don't need it.

```sh
npx expo install llama.rn
```

For Expo, add `"llama.rn"` to `plugins` in `app.json`. In production builds this also asks
iOS for the increased memory limit.

**Pick a model, download it, chat:**

```ts
import { ModelManager } from 'rn-easy-ai';
import { LocalLLM } from 'rn-easy-ai/llm';

// Show LocalLLM.models in your UI and let the user choose.
// LocalLLM.recommendedModel() suggests one for the device's RAM.
const model = 'qwen2.5-0.5b';
await ModelManager.ensure(model, { onProgress: (p) => setProgress(p.fraction) });

const llm = await LocalLLM.load({ model }); // never touches the network
const reply = await llm.chat(
  [{ role: 'user', content: 'Tóm tắt đoạn văn sau: ...' }],
  { onToken: (t) => setText((s) => s + t) },
);
await llm.dispose(); // free the memory when leaving the screen
```

| Model id | Model | Download | Memory | Recommended for |
|---|---|---|---|---|
| `qwen2.5-0.5b` | Qwen2.5 0.5B Instruct (Q4_K_M) · Lite | 491 MB | ~0.9 GB | Most phones (3 GB+ RAM). Short answers, classifying and extracting |
| `qwen2.5-1.5b` | Qwen2.5 1.5B Instruct (Q4_K_M) · Standard | 1.1 GB | ~1.8 GB | 6 GB+ RAM. Chat, summaries, rewriting |

**Safety built in:**

- Downloads are pinned to a fixed version of Qwen's official files and checked against their
  size and checksum. They are stored where the OS never deletes them, and excluded from
  iCloud and Google backups.
- `ensure` refuses to start when there isn't enough free storage (`insufficient-storage`).
  `load` refuses when the app doesn't have enough free memory (`insufficient-memory`),
  instead of the OS killing the app.
- Native errors become `OnDeviceAIError`s (`llm-failed`). One reply runs at a time
  (`llm-busy`). `llm.stop()` stops a reply early.
- Replies are capped at 512 tokens by default. A default Vietnamese system prompt tells the
  model to answer briefly, say when it doesn't know, and refuse harmful requests. Pass your
  own as `systemPrompt`, or as the first message.

> ⚠️ **Small models make mistakes and can make up facts.** Don't use replies for medical,
> legal or financial advice, or for identity decisions, and show users that the text is
> AI-generated. The model only returns text: it can't take actions in your app.

---

## Run your own ONNX model

Use the same runtime for image classification, OCR, embeddings or any other ONNX model.

```ts
import { loadOnnxModel, tensor, asFloat32, output } from 'rn-easy-ai';

const session = await loadOnnxModel(modelFileUri, { threads: 4, providers: ['cpu'] });

const outputs = await session.run([
  tensor('input', 'float32', imageData, [1, 3, 224, 224]),
]);
const scores = asFloat32(output(outputs, 'logits'));

session.dispose();
```

- `run()` works on a background thread, so the UI stays smooth.
- `runSync()` runs on the calling thread, for frame processors.
- `providers` can include `'coreml'` (iOS), `'nnapi'` (Android), `'xnnpack'` and `'cpu'`.
  Check which ones are available with `runtimeInfo().availableProviders`.
- Supported tensor types: `float32`, `float16`, `int64`, `int32`, `int8`, `uint8`, `bool`.

### Images as input

`imageToTensor` turns a photo into the `float32` tensor a vision model expects. It decodes
JPEG, PNG or BMP, turns the image upright using its EXIF orientation (photos from a phone
camera are often stored sideways), resizes it and normalizes it, all on a background thread.

```ts
import { imageToTensor, loadOnnxModel, tensor, toImageCoords } from 'rn-easy-ai';

const img = await imageToTensor(photoUri, {
  width: 640,
  height: 640,
  fit: 'contain', // keep the aspect ratio and pad the borders ('stretch' is the default)
  mean: [0.485, 0.456, 0.406], // ImageNet values; use what your model was trained with
  std: [0.229, 0.224, 0.225],
});
const outputs = await session.run([tensor('images', 'float32', img.data, img.shape)]);

// Map a point the model returned (in 640×640 tensor pixels) back onto the photo.
const corner = toImageCoords(img, 120, 300);
```

| Option | Default | |
|---|---|---|
| `width`, `height` | — | Output size. Set one and the other follows the aspect ratio |
| `fit` | `'stretch'` | `'contain'` keeps the aspect ratio and pads with `padValue` (0–255) |
| `layout` | `'nchw'` | `[1, C, H, W]`. `'nhwc'` gives `[1, H, W, C]` |
| `color` | `'rgb'` | `'bgr'`, or `'gray'` for one channel |
| `mean`, `std` | 0, 1 | Each value becomes `(pixel / 255 - mean) / std`. Pass 1 value or 1 per channel |

**Raw pixels**, such as a camera frame, go through `pixelsToTensor` instead. It takes 8-bit
`rgb`, `rgba` or `bgra` pixels (with optional row padding), turns them upright and runs
synchronously, so it can be called from a frame processor. A 1280×720 frame takes a few
milliseconds:

```ts
const img = pixelsToTensor(
  frameBuffer,
  { width: 1280, height: 720, bytesPerRow: 5120, format: 'bgra', rotation: 90 },
  { width: 640, height: 640 },
);
```

`rotation` is how far the pixels must turn clockwise to be upright (0, 90, 180 or 270), and
`mirror: true` flips them, for a front camera.

Resizing matches PIL's bilinear filter, which most PyTorch training pipelines use. Pass a
local path or `file://` URI: copy `content://` (Android) or `ph://` (iOS photo library) images
to a file first. HEIC and WebP are not supported yet, so ask your photo picker for JPEG.

---

## Models

Every model the library supports, in one place. Models marked **Auto** download the first
time you load them. **Manual** ones you add to your app yourself (see the notes below).

| Feature | Model id | Model | Size | Languages | Download | License |
|---|---|---|---|---|---|---|
| Text-to-speech | `kokoro-vi-lite` | Kokoro Vietnamese Lite (8-bit) · **default** | 92 MB | Vietnamese | Auto | Apache-2.0 |
| Text-to-speech | `kokoro-vi` | Kokoro Vietnamese (full precision) | 326 MB | Vietnamese | Auto | Apache-2.0 |
| Text-to-speech | `kokoro-en` | Kokoro v1.0 English (8-bit), 28 voices ([list](#english)) | 149 MB | American and British English | Auto | Apache-2.0 |
| Speech-to-text | `stt-zipformer-vi` | Zipformer Vietnamese (8-bit), ~70k hours of training data | 77 MB | Vietnamese | Auto | Apache-2.0 |
| Speech-to-text | `stt-zipformer-en` | Zipformer English (8-bit), LibriSpeech | 70 MB | English | Auto | Apache-2.0 |
| Speech-to-text | `vad-silero` | Silero VAD, finds pauses in speech | 0.6 MB | Any | Auto | MIT |
| TTS voices | `kokoro-vi-voice-<voice>` | 13 Kokoro voices ([list](#voices)) | 0.5 MB each | Vietnamese | Auto | Apache-2.0 |
| Speaker verification | `speaker-campplus-en` | CAM++ (3D-Speaker) · **recommended** | 28 MB | English-trained; worked on Vietnamese speech in our tests | Auto | Apache-2.0 |
| Speaker verification | `speaker-campplus-zh-en` | CAM++ Advanced (3D-Speaker) | 26 MB | Chinese + English | Auto | Apache-2.0 |
| Speaker verification | `speaker-eres2net-en` | ERes2Net (3D-Speaker) | 25 MB | English | Auto | Apache-2.0 |
| Speaker verification | `speaker-resnet34-en` | ResNet34 (WeSpeaker) | 25 MB | English | Auto | Apache-2.0 |
| Speaker verification | `speaker-titanet-small` | TitaNet Small (NVIDIA NeMo) | 38 MB | English | Auto | CC-BY-4.0 ¹ |
| OCR (text recognition) | — | EasyOCR `latin_g2` | 15.4 MB | Vietnamese, English, Latin scripts | Manual ² | Apache-2.0 |
| Text-to-speech | — | Any [Piper](https://github.com/rhasspy/piper) voice (sherpa-onnx format) | Varies | Many | Manual ³ | Per voice |
| Object detection | `dfine-n-coco` | D-FINE-N, 80 COCO classes | 16 MB | — | Auto | Apache-2.0 |
| Voice analysis | — | No model needed | 0 | Any | — | — |
| Local LLM | `qwen2.5-0.5b` | Qwen2.5 0.5B Instruct (Q4_K_M) | 491 MB | Vietnamese, English, many more | Auto ⁴ | Apache-2.0 |
| Local LLM | `qwen2.5-1.5b` | Qwen2.5 1.5B Instruct (Q4_K_M) | 1.1 GB | Vietnamese, English, many more | Auto ⁴ | Apache-2.0 |

**Audio formats:** Kokoro (Vietnamese and English) outputs 24 kHz mono. Speaker and speech-to-text models work on 16 kHz audio;
other sample rates are resampled for you.

1. Check the CC-BY-4.0 attribution terms before shipping it in an app.
2. Export it with `scripts/models/convert_easyocr_onnx.py` (see
   [Vietnamese OCR](#get-the-model)).
3. Download and extract the voice folder yourself (see [Piper voices](#piper-voices)).
4. Downloaded with `ModelManager.ensure`, never by `LocalLLM.load` (see [Local LLM](#local-llm-chat)).

---

## Managing models

Models download automatically the first time you load them, then stay on the device.
Every download is checked against its expected size and checksum, so a broken or replaced
file is never used.

Models are stored in the app's cache folder, so they are not included in the user's
iCloud or Google backup. If the phone runs very low on storage, the system may clear that
folder; the model is then downloaded again the next time it is needed. Models saved by
version 0.1.2 or earlier are moved there automatically. LLMs are the exception: they are
stored in a folder the system never clears (also excluded from backups), so they keep
working offline.

`ModelManager` lets you control downloads:

```ts
import { KokoroVietnamese, ModelManager } from 'rn-easy-ai';

// Download ahead of time, e.g. on a settings screen (see the hook below for a progress bar)
await ModelManager.ensure('kokoro-vi-lite', {
  onProgress: (p) => setProgress(p.fraction),
});

// Download every Kokoro voice at once (13 × 0.5 MB)
for (const voice of KokoroVietnamese.voices) {
  await ModelManager.ensure(`kokoro-vi-voice-${voice.id}`);
}

ModelManager.isDownloaded('kokoro-vi-lite'); // true / false
ModelManager.usedBytes();                    // storage used by all models
ModelManager.delete('kokoro-vi-lite');       // free up space
ModelManager.list();                         // every model, with size and license
```

### Showing download progress

Models range from 0.5 MB to 1.1 GB, so show progress for anything large. The library has no
UI of its own: `useModelDownload` gives you the state, and you draw the progress bar in your
app's style.

```tsx
import { Button, Text, View } from 'react-native';
import { useModelDownload } from 'rn-easy-ai';

function ModelDownloader({ id }: { id: string }) {
  const { status, progress, error, sizeMb, start } = useModelDownload(id);

  if (status === 'done') return <Text>Ready to use offline</Text>;
  if (status === 'idle') return <Button title={`Download (${sizeMb} MB)`} onPress={start} />;
  if (status === 'error') return <Button title={`Retry: ${error?.message}`} onPress={start} />;

  // Downloading. `fraction` is -1 when the server doesn't report a size: show a spinner then.
  const fraction = progress?.fraction ?? -1;
  return (
    <View>
      <View style={{ height: 6, backgroundColor: '#e5e5e5', borderRadius: 3 }}>
        <View
          style={{
            height: 6,
            width: `${Math.max(0, fraction) * 100}%`,
            backgroundColor: '#2563eb',
            borderRadius: 3,
          }}
        />
      </View>
      <Text>
        {fraction >= 0
          ? `${Math.round(fraction * 100)}% of ${sizeMb} MB`
          : `${Math.round((progress?.written ?? 0) / 1048576)} MB downloaded`}
      </Text>
    </View>
  );
}
```

| Field | Description |
|---|---|
| `status` | `idle` (not on the device), `downloading`, `done` or `error` |
| `progress` | `{ written, total, fraction }` while downloading, otherwise `null`. Updates at most once per percent |
| `error` | The `OnDeviceAIError` when `status` is `error`, e.g. `download-failed` or `insufficient-storage` |
| `sizeMb` | Download size, to show before the user starts. Ask before large downloads such as the LLMs |
| `start()` | Starts the download, or joins one already running. Resolves with the model's path, or `null` on failure |

Tips:

- Downloads keep going if the user leaves the screen. Opening the screen again and calling
  `start()` joins the running download instead of starting a new one.
- Suggest Wi-Fi before downloading the LLMs (491 MB and 1.1 GB).
- Without the hook (for example outside React), pass `onProgress` to `ModelManager.ensure`
  or to any `load()` call, as shown above.

**Host the models yourself** (your CDN, Cloudflare R2, S3, ...). Upload the files
unchanged: each download is still checked against the original file's checksum.

```ts
ModelManager.configure({
  resolveUrl: (file, model) => `https://cdn.example.com/models/${model.id}/${file.name}`,
});
```

**Use files already on the device** instead of downloading, for example a voice bundled
with your app so it works offline from the first launch:

```ts
ModelManager.install('kokoro-vi-voice-mai_linh', { 'voice.f32': localFileUri });
```

---

## Troubleshooting

**"Native module not found" / the app crashes on start**
You are probably using Expo Go. Build a development build with `npx expo run:ios` or
`npx expo run:android`.

**The first build takes a long time**
It downloads the AI runtime once (about 45 MB). Later builds use the cache in
`~/.cache/rn-easy-ai`.

**`kokoro-vi-voice-...` fails to download**
Check the voice id against the [voice list](#voices) and that the device is online for the
first use. To work without a network from the start, bundle the voice and register it with
`ModelManager.install` (see [Managing models](#managing-models)).

**Speech is slow on the first call**
The first call loads the model into memory. Load it once (for example when the screen
opens), reuse it, and call `dispose()` when you leave.

**Conflicts with other AI libraries**
Don't add `onnxruntime-react-native` or another sherpa-onnx wrapper to the same app. Each one
brings its own copy of ONNX Runtime, and the copies clash. This library already includes it.

---

## How it works

```
Your app        KokoroVietnamese   SpeakerVerifier   PiperVoice   loadOnnxModel
                       │                  │               │             │
Native (C++)      OnnxSession      SpeakerEmbedder    OfflineTts   OnnxSession
                       │                  └── sherpa-onnx ─┘            │
                       └──────────── ONNX Runtime 1.27.0 ──────────────┘
```

All features share **one ONNX Runtime**, so your app includes it only once. The native code
is written once in C++ (with [Nitro Modules](https://nitro.margelo.com)) and runs on both iOS
and Android.

---

## License

MIT

Bundled headers: ONNX Runtime (MIT), sherpa-onnx (Apache-2.0) and stb_image (MIT or public domain). The OCR model comes from
EasyOCR (Apache-2.0). Each model has its own
license, which you can see with `ModelManager.list()`.
