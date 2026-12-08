#include "HybridOnDeviceAI.hpp"
#include "DeviceInfo.hpp"
#include "HybridOfflineTts.hpp"
#include "HybridOnnxSession.hpp"
#include "HybridSpeakerEmbedder.hpp"
#include "HybridSpeechRecognizer.hpp"
#include "HybridVoiceActivityDetector.hpp"
#include "ImageDecoder.hpp"
#include "OrtShared.hpp"

#include <NitroModules/ArrayBuffer.hpp>
#include <NitroModules/Promise.hpp>
#include <algorithm>
#include <cstring>
#include <sherpa-onnx/c-api/c-api.h>
#include <stdexcept>

namespace margelo::nitro::ondeviceai {

namespace {

constexpr int kDefaultThreads = 4;
// On iOS, ORT 1.27 running single-threaded returns all-NaN output for Kokoro Lite (8-bit),
// while 2+ threads are correct. So sessions never get fewer than 2 threads.
constexpr int kMinThreads = 2;

/** Appends `provider` to `options`. Returns false if this ORT build doesn't have it. */
bool tryAppendProvider(Ort::SessionOptions& options, ExecutionProvider provider, int threads) {
  try {
    switch (provider) {
      case ExecutionProvider::CPU:
        return true;
      case ExecutionProvider::XNNPACK:
        options.AppendExecutionProvider("XNNPACK", {{"intra_op_num_threads", std::to_string(threads)}});
        // XNNPACK brings its own thread pool, so ORT's own pool can stay small (see kMinThreads).
        options.SetIntraOpNumThreads(kMinThreads);
        return true;
      case ExecutionProvider::COREML:
        options.AppendExecutionProvider("CoreML", {});
        return true;
      case ExecutionProvider::NNAPI:
        options.AppendExecutionProvider("NNAPI", {});
        return true;
    }
  } catch (const Ort::Exception&) {
    // Not compiled into this ORT build: fall through to the next provider.
  }
  return false;
}

} // namespace

std::string HybridOnDeviceAI::getOnnxRuntimeVersion() {
  return Ort::GetVersionString();
}

std::vector<ExecutionProvider> HybridOnDeviceAI::getAvailableProviders() {
  return availableProviders();
}

MemoryInfo HybridOnDeviceAI::memoryInfo() {
  return MemoryInfo(static_cast<double>(totalMemoryBytes()), static_cast<double>(availableMemoryBytes()));
}

bool HybridOnDeviceAI::excludeFromBackup(const std::string& path) {
  return ondeviceai::excludeFromBackup(toFsPath(path));
}

std::shared_ptr<Promise<std::shared_ptr<HybridOnnxSessionSpec>>>
HybridOnDeviceAI::createSession(const std::string& modelPath, const SessionOptions& options) {
  std::string path = toFsPath(modelPath);
  int threads = std::clamp(static_cast<int>(options.threads.value_or(kDefaultThreads)), kMinThreads, 16);
  std::vector<ExecutionProvider> providers = options.providers.value_or(std::vector<ExecutionProvider>{});

  return Promise<std::shared_ptr<HybridOnnxSessionSpec>>::async(
      [path, threads, providers]() -> std::shared_ptr<HybridOnnxSessionSpec> {
        Ort::SessionOptions sessionOptions;
        sessionOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        sessionOptions.SetIntraOpNumThreads(threads);
        for (ExecutionProvider provider : providers) {
          tryAppendProvider(sessionOptions, provider, threads);
        }
        auto session = std::make_unique<Ort::Session>(ortEnv(), path.c_str(), sessionOptions);
        return std::make_shared<HybridOnnxSession>(std::move(session));
      });
}

std::shared_ptr<Promise<std::shared_ptr<HybridSpeakerEmbedderSpec>>>
HybridOnDeviceAI::createSpeakerEmbedder(const std::string& modelPath, double threads) {
  std::string path = toFsPath(modelPath);
  int numThreads = std::clamp(static_cast<int>(threads), 1, 8);

  return Promise<std::shared_ptr<HybridSpeakerEmbedderSpec>>::async(
      [path, numThreads]() -> std::shared_ptr<HybridSpeakerEmbedderSpec> {
        SherpaOnnxSpeakerEmbeddingExtractorConfig config;
        std::memset(&config, 0, sizeof(config));
        config.model = path.c_str();
        config.num_threads = numThreads;
        config.provider = "cpu";

        const SherpaOnnxSpeakerEmbeddingExtractor* extractor = SherpaOnnxCreateSpeakerEmbeddingExtractor(&config);
        if (extractor == nullptr) throw std::runtime_error("Could not load speaker model: " + path);
        return std::make_shared<HybridSpeakerEmbedder>(extractor);
      });
}

std::shared_ptr<Promise<std::shared_ptr<HybridOfflineTtsSpec>>>
HybridOnDeviceAI::createVitsTts(const VitsTtsConfig& config) {
  std::string model = toFsPath(config.model);
  std::string tokens = toFsPath(config.tokens);
  std::string dataDir = config.dataDir ? toFsPath(*config.dataDir) : "";
  std::string lexicon = config.lexicon ? toFsPath(*config.lexicon) : "";
  int numThreads = std::clamp(static_cast<int>(config.threads.value_or(2)), 1, 8);

  return Promise<std::shared_ptr<HybridOfflineTtsSpec>>::async(
      [model, tokens, dataDir, lexicon, numThreads]() -> std::shared_ptr<HybridOfflineTtsSpec> {
        SherpaOnnxOfflineTtsConfig ttsConfig;
        std::memset(&ttsConfig, 0, sizeof(ttsConfig));
        ttsConfig.model.vits.model = model.c_str();
        ttsConfig.model.vits.tokens = tokens.c_str();
        ttsConfig.model.vits.data_dir = dataDir.c_str();
        ttsConfig.model.vits.lexicon = lexicon.c_str();
        ttsConfig.model.vits.noise_scale = 0.667f;
        ttsConfig.model.vits.noise_scale_w = 0.8f;
        ttsConfig.model.vits.length_scale = 1.0f;
        ttsConfig.model.num_threads = numThreads;
        ttsConfig.model.provider = "cpu";
        ttsConfig.max_num_sentences = 1;
        ttsConfig.silence_scale = 0.2f;

        const SherpaOnnxOfflineTts* tts = SherpaOnnxCreateOfflineTts(&ttsConfig);
        if (tts == nullptr) throw std::runtime_error("Could not load TTS model: " + model);
        return std::make_shared<HybridOfflineTts>(tts);
      });
}

std::shared_ptr<Promise<std::shared_ptr<HybridOfflineTtsSpec>>>
HybridOnDeviceAI::createKokoroTts(const KokoroTtsConfig& config) {
  std::string model = toFsPath(config.model);
  std::string voices = toFsPath(config.voices);
  std::string tokens = toFsPath(config.tokens);
  std::string dataDir = toFsPath(config.dataDir);
  std::string lexicon = config.lexicon ? toFsPath(*config.lexicon) : "";
  std::string lang = config.lang.value_or("");
  int numThreads = std::clamp(static_cast<int>(config.threads.value_or(2)), 1, 8);

  return Promise<std::shared_ptr<HybridOfflineTtsSpec>>::async(
      [model, voices, tokens, dataDir, lexicon, lang, numThreads]() -> std::shared_ptr<HybridOfflineTtsSpec> {
        SherpaOnnxOfflineTtsConfig ttsConfig;
        std::memset(&ttsConfig, 0, sizeof(ttsConfig));
        ttsConfig.model.kokoro.model = model.c_str();
        ttsConfig.model.kokoro.voices = voices.c_str();
        ttsConfig.model.kokoro.tokens = tokens.c_str();
        ttsConfig.model.kokoro.data_dir = dataDir.c_str();
        ttsConfig.model.kokoro.lexicon = lexicon.c_str();
        ttsConfig.model.kokoro.lang = lang.c_str();
        ttsConfig.model.kokoro.length_scale = 1.0f;
        ttsConfig.model.num_threads = numThreads;
        ttsConfig.model.provider = "cpu";
        ttsConfig.max_num_sentences = 1;
        ttsConfig.silence_scale = 0.2f;

        const SherpaOnnxOfflineTts* tts = SherpaOnnxCreateOfflineTts(&ttsConfig);
        if (tts == nullptr) throw std::runtime_error("Could not load Kokoro model: " + model);
        return std::make_shared<HybridOfflineTts>(tts);
      });
}

std::shared_ptr<Promise<std::shared_ptr<HybridSpeechRecognizerSpec>>>
HybridOnDeviceAI::createOfflineRecognizer(const OfflineRecognizerConfig& config) {
  std::string encoder = toFsPath(config.encoder);
  std::string decoder = toFsPath(config.decoder);
  std::string joiner = toFsPath(config.joiner);
  std::string tokens = toFsPath(config.tokens);
  int numThreads = std::clamp(static_cast<int>(config.threads.value_or(2)), 1, 8);

  return Promise<std::shared_ptr<HybridSpeechRecognizerSpec>>::async(
      [encoder, decoder, joiner, tokens, numThreads]() -> std::shared_ptr<HybridSpeechRecognizerSpec> {
        SherpaOnnxOfflineRecognizerConfig recognizerConfig;
        std::memset(&recognizerConfig, 0, sizeof(recognizerConfig));
        recognizerConfig.feat_config.sample_rate = 16000;
        recognizerConfig.feat_config.feature_dim = 80;
        recognizerConfig.model_config.transducer.encoder = encoder.c_str();
        recognizerConfig.model_config.transducer.decoder = decoder.c_str();
        recognizerConfig.model_config.transducer.joiner = joiner.c_str();
        recognizerConfig.model_config.tokens = tokens.c_str();
        recognizerConfig.model_config.num_threads = numThreads;
        recognizerConfig.model_config.provider = "cpu";
        recognizerConfig.decoding_method = "greedy_search";

        const SherpaOnnxOfflineRecognizer* recognizer = SherpaOnnxCreateOfflineRecognizer(&recognizerConfig);
        if (recognizer == nullptr) throw std::runtime_error("Could not load speech recognition model: " + encoder);
        return std::make_shared<HybridSpeechRecognizer>(recognizer);
      });
}

std::shared_ptr<Promise<std::shared_ptr<HybridVoiceActivityDetectorSpec>>>
HybridOnDeviceAI::createVad(const VadConfig& config) {
  std::string model = toFsPath(config.model);
  auto threshold = static_cast<float>(config.threshold.value_or(0.5));
  auto minSilence = static_cast<float>(config.minSilenceDuration.value_or(0.5));
  auto minSpeech = static_cast<float>(config.minSpeechDuration.value_or(0.25));
  auto maxSpeech = static_cast<float>(config.maxSpeechDuration.value_or(20));

  return Promise<std::shared_ptr<HybridVoiceActivityDetectorSpec>>::async(
      [model, threshold, minSilence, minSpeech, maxSpeech]() -> std::shared_ptr<HybridVoiceActivityDetectorSpec> {
        // Silero VAD at 16 kHz reads 512-sample windows.
        constexpr int32_t kWindowSize = 512;
        SherpaOnnxVadModelConfig vadConfig;
        std::memset(&vadConfig, 0, sizeof(vadConfig));
        vadConfig.silero_vad.model = model.c_str();
        vadConfig.silero_vad.threshold = threshold;
        vadConfig.silero_vad.min_silence_duration = minSilence;
        vadConfig.silero_vad.min_speech_duration = minSpeech;
        vadConfig.silero_vad.max_speech_duration = maxSpeech;
        vadConfig.silero_vad.window_size = kWindowSize;
        vadConfig.sample_rate = 16000;
        vadConfig.num_threads = 1;
        vadConfig.provider = "cpu";

        // The buffer holds the utterance in progress, so it must outlast maxSpeechDuration.
        const SherpaOnnxVoiceActivityDetector* vad =
            SherpaOnnxCreateVoiceActivityDetector(&vadConfig, maxSpeech + 10.0f);
        if (vad == nullptr) throw std::runtime_error("Could not load VAD model: " + model);
        return std::make_shared<HybridVoiceActivityDetector>(vad, kWindowSize);
      });
}

namespace {

image::Options toDecodeOptions(const ImageTensorOptions& options) {
  image::Options decode;
  if (options.width) decode.width = static_cast<int>(*options.width);
  if (options.height) decode.height = static_cast<int>(*options.height);
  decode.fit = options.fit == ImageFit::CONTAIN ? image::Fit::Contain : image::Fit::Stretch;
  decode.layout = options.layout == ImageLayout::NHWC ? image::Layout::NHWC : image::Layout::NCHW;
  ImageColor color = options.color.value_or(ImageColor::RGB);
  decode.color = color == ImageColor::GRAY ? image::Color::Gray
                 : color == ImageColor::BGR ? image::Color::BGR
                                            : image::Color::RGB;
  if (options.mean) decode.mean.assign(options.mean->begin(), options.mean->end());
  if (options.std) decode.std.assign(options.std->begin(), options.std->end());
  decode.padValue = static_cast<float>(options.padValue.value_or(0));
  return decode;
}

ImageTensor toImageTensor(const image::Result& result) {
  size_t bytes = result.data.size() * sizeof(float);
  auto data = ArrayBuffer::allocate(bytes);
  std::memcpy(data->data(), result.data.data(), bytes);
  std::vector<double> shape(result.shape.begin(), result.shape.end());
  return ImageTensor(data, std::move(shape), result.sourceWidth, result.sourceHeight, result.scaleX, result.scaleY,
                     result.offsetX, result.offsetY);
}

} // namespace

std::shared_ptr<Promise<ImageTensor>>
HybridOnDeviceAI::imageToTensor(const std::string& path, const ImageTensorOptions& options) {
  std::string file = toFsPath(path);
  image::Options decode = toDecodeOptions(options);
  return Promise<ImageTensor>::async(
      [file, decode]() -> ImageTensor { return toImageTensor(image::fromFile(file, decode)); });
}

ImageTensor HybridOnDeviceAI::pixelsToTensor(const std::shared_ptr<ArrayBuffer>& pixels, const PixelsInfo& info,
                                             const ImageTensorOptions& options) {
  image::PixelsInfo in;
  in.width = static_cast<int>(info.width);
  in.height = static_cast<int>(info.height);
  in.bytesPerRow = static_cast<size_t>(info.bytesPerRow.value_or(0));
  in.format = info.format == PixelFormat::RGB    ? image::PixelFormat::RGB
              : info.format == PixelFormat::BGRA ? image::PixelFormat::BGRA
                                                 : image::PixelFormat::RGBA;
  in.rotation = static_cast<int>(info.rotation.value_or(0));
  in.mirror = info.mirror.value_or(false);
  // Synchronous: the buffer (often a camera frame owned by another library) is only read here.
  return toImageTensor(image::fromPixels(pixels->data(), pixels->size(), in, toDecodeOptions(options)));
}

} // namespace margelo::nitro::ondeviceai
