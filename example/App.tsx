import { Asset } from 'expo-asset';
import { useAudioPlayer } from 'expo-audio';
import { File } from 'expo-file-system';
import { StatusBar } from 'expo-status-bar';
import { useEffect, useState } from 'react';
import { Button, ScrollView, StyleSheet, Text, View } from 'react-native';
import {
  KokoroEnglish,
  KokoroVietnamese,
  ModelManager,
  SpeakerVerifier,
  runtimeInfo,
  resample,
  saveWav,
  type SpeechAudio,
} from 'rn-easy-ai';
import { LocalLLM, type LlmModelId } from 'rn-easy-ai/llm';

// The demo bundles two voices so they work offline from the first launch. Other voices
// download automatically when first used.
const BUNDLED_VOICES = {
  mai_linh: require('./assets/voices/mai_linh.f32'),
  duc_an: require('./assets/voices/duc_an.f32'),
};

async function installBundledVoices() {
  for (const [id, module] of Object.entries(BUNDLED_VOICES)) {
    const modelId = `kokoro-vi-voice-${id}`;
    if (ModelManager.isDownloaded(modelId)) continue;
    const [asset] = await Asset.loadAsync(module);
    ModelManager.install(modelId, { 'voice.f32': asset!.localUri! });
  }
}

const seconds = (audio: SpeechAudio) => (audio.samples.length / audio.sampleRate).toFixed(1);

function stats(values: ArrayLike<number>) {
  let peak = 0;
  let nan = 0;
  for (let i = 0; i < values.length; i++) {
    const v = values[i]!;
    if (!Number.isFinite(v)) nan++;
    else peak = Math.max(peak, Math.abs(v));
  }
  return `n=${values.length} peak=${peak.toFixed(3)} nonFinite=${nan}`;
}

export default function App() {
  const [log, setLog] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [lastWav, setLastWav] = useState<string | null>(null);
  const player = useAudioPlayer(lastWav);

  const append = (line: string) => {
    console.log(`[selftest] ${line}`);
    setLog((l) => [...l, line]);
  };

  const logProgress = (label: string) => {
    let last = -1;
    return (p: { fraction: number }) => {
      const pct = Math.floor(p.fraction * 10) * 10;
      if (p.fraction >= 0 && pct > last) {
        last = pct;
        append(`  ${label} ${pct}%`);
      }
    };
  };

  const run = (name: string, task: () => Promise<void>) => async () => {
    setBusy(true);
    append(`▶ ${name}`);
    const started = Date.now();
    try {
      await task();
      append(`✓ ${name} (${((Date.now() - started) / 1000).toFixed(1)}s)`);
    } catch (e) {
      append(`✗ ${name}: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setBusy(false);
    }
  };

  const showRuntime = run('Runtime', async () => {
    const info = runtimeInfo();
    append(`ONNX Runtime ${info.onnxRuntimeVersion}, providers: ${info.availableProviders.join(', ')}`);
  });

  const speak = run('Kokoro Vietnamese', async () => {
    await installBundledVoices();
    const tts = await KokoroVietnamese.load({
      onProgress: logProgress('model'),
    });
    const audio = await tts.synthesize('Xin chào! Đây là giọng nói chạy hoàn toàn trên điện thoại.', {
      voice: 'mai_linh',
    });
    append(`  ${seconds(audio)}s of audio at ${audio.sampleRate} Hz (${stats(audio.samples)})`);
    setLastWav(saveWav(audio));
    tts.dispose();

    const voiceBytes = await new File(ModelManager.path('kokoro-vi-voice-mai_linh')).bytes();
    const pack = new Float32Array(voiceBytes.slice().buffer);
    append(`  voicepack: ${stats(pack)}`);
    const cpuOnly = await KokoroVietnamese.load({ providers: ['cpu'] });
    const cpuAudio = await cpuOnly.synthesize('Xin chào Việt Nam.', { voice: 'mai_linh' });
    append(`  cpu only: ${stats(cpuAudio.samples)}`);
    cpuOnly.dispose();
  });

  const speakEnglish = run('Kokoro English', async () => {
    const tts = await KokoroEnglish.load({ onProgress: logProgress('model') });
    const audio = await tts.synthesize('Hello! This voice runs entirely on your phone. It is 5:30 pm and 75% done.', {
      voice: 'af_heart',
    });
    append(`  ${seconds(audio)}s of audio at ${audio.sampleRate} Hz (${stats(audio.samples)})`);
    setLastWav(saveWav(audio));
    tts.dispose();
  });

  // Speaker ID and Kokoro share one ONNX Runtime. Embedding Kokoro's own output checks both:
  // two sentences in the same voice should score higher than two different voices.
  const speakerSelfTest = run('Speaker verification', async () => {
    await installBundledVoices();
    const tts = await KokoroVietnamese.load();
    const say = (text: string, voice: 'mai_linh' | 'duc_an') => tts.synthesize(text, { voice });
    const a1 = await say('Hôm nay trời rất đẹp, chúng ta cùng đi dạo nhé.', 'mai_linh');
    const a2 = await say('Tôi thích đọc sách vào buổi tối cuối tuần.', 'mai_linh');
    const b1 = await say('Hôm nay trời rất đẹp, chúng ta cùng đi dạo nhé.', 'duc_an');
    tts.dispose();

    const verifier = await SpeakerVerifier.load('speaker-campplus-en', {
      onProgress: logProgress('speaker model'),
    });
    append(`  clip a1: ${stats(a1.samples)}`);
    const { native } = require('../packages/rn-easy-ai/src/native');
    const raw = await native()
      .createSpeakerEmbedder(ModelManager.path('speaker-campplus-en'), 2)
      .then((e: any) => e.embed(resample(a1.samples, 24000, 16000).slice().buffer, 16000));
    append(`  raw embedding: ${stats(new Float32Array(raw))}`);
    const voiceprint = await verifier.enroll([a1]);
    const same = await verifier.verify(a2, voiceprint);
    const other = await verifier.verify(b1, voiceprint);
    append(`  same voice:      ${same.score.toFixed(3)} ${same.isMatch ? '✅' : '❌'}`);
    append(`  different voice: ${other.score.toFixed(3)} ${other.isMatch ? '✅' : '❌'}`);
    if (!(same.score > other.score)) throw new Error('Same-voice score should be higher');
    verifier.dispose();
  });

  // The user picks a model, it downloads once, then everything runs offline.
  const chat = (model: LlmModelId) =>
    run(`LLM ${model}`, async () => {
      append(`  recommended for this device: ${LocalLLM.recommendedModel()}`);
      await ModelManager.ensure(model, { onProgress: logProgress('download') });
      const llm = await LocalLLM.load({ model });
      const reply = await llm.chat([{ role: 'user', content: 'Giới thiệu ngắn gọn về Hà Nội trong 3 câu.' }], {
        maxTokens: 200,
      });
      append(`  ${reply.text}`);
      append(`  ${reply.tokens} tokens, ${reply.tokensPerSecond.toFixed(1)} tok/s, stopped by ${reply.stoppedBy}`);
      await llm.dispose();
    });

  // A self-test app: run everything once on launch, so results also show up in the Metro log.
  useEffect(() => {
    (async () => {
      console.log('[selftest] start v4');
      await showRuntime();
      await speak();
      await speakerSelfTest();
      console.log('[selftest] done');
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <View style={styles.container}>
      <StatusBar style="auto" />
      <Text style={styles.title}>rn-easy-ai</Text>
      <View style={styles.buttons}>
        <Button title="Runtime info" onPress={showRuntime} disabled={busy} />
        <Button title="Speak (Kokoro VI)" onPress={speak} disabled={busy} />
        <Button title="Speak (Kokoro EN)" onPress={speakEnglish} disabled={busy} />
        <Button title="Play last" onPress={() => player.play()} disabled={busy || !lastWav} />
        <Button title="Speaker self-test" onPress={speakerSelfTest} disabled={busy} />
        <Button title="LLM Lite (0.5B, 491 MB)" onPress={chat('qwen2.5-0.5b')} disabled={busy} />
        <Button title="LLM Standard (1.5B, 1.1 GB)" onPress={chat('qwen2.5-1.5b')} disabled={busy} />
      </View>
      <ScrollView style={styles.log}>
        {log.map((line, i) => (
          <Text key={i} style={styles.line}>
            {line}
          </Text>
        ))}
      </ScrollView>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, paddingTop: 64, paddingHorizontal: 16, backgroundColor: '#fff' },
  title: { fontSize: 20, fontWeight: '600', marginBottom: 12 },
  buttons: { gap: 4 },
  log: { marginTop: 16, flex: 1 },
  line: { fontFamily: 'Menlo', fontSize: 12, marginBottom: 4 },
});
