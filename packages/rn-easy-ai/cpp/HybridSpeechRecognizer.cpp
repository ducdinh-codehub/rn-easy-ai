#include "HybridSpeechRecognizer.hpp"

#include <NitroModules/ArrayBuffer.hpp>
#include <NitroModules/Promise.hpp>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace margelo::nitro::ondeviceai {

HybridSpeechRecognizer::HybridSpeechRecognizer(const SherpaOnnxOfflineRecognizer* recognizer)
    : HybridObject(TAG), _recognizer(recognizer) {}

HybridSpeechRecognizer::~HybridSpeechRecognizer() {
  dispose();
}

void HybridSpeechRecognizer::dispose() {
  std::lock_guard lock(_mutex);
  if (_recognizer != nullptr) {
    SherpaOnnxDestroyOfflineRecognizer(_recognizer);
    _recognizer = nullptr;
  }
}

std::shared_ptr<Promise<RecognitionResult>>
HybridSpeechRecognizer::transcribe(const std::shared_ptr<ArrayBuffer>& samples, double sampleRate) {
  // Copy on the JS thread, the JS-owned buffer may be collected meanwhile.
  size_t count = samples->size() / sizeof(float);
  auto owned = std::make_shared<std::vector<float>>(count);
  std::memcpy(owned->data(), samples->data(), count * sizeof(float));

  auto self = shared_cast<HybridSpeechRecognizer>();
  auto rate = static_cast<int32_t>(sampleRate);
  return Promise<RecognitionResult>::async([self, owned, rate]() {
    std::lock_guard lock(self->_mutex);
    if (self->_recognizer == nullptr) throw std::runtime_error("SpeechRecognizer was disposed.");

    // sherpa-onnx resamples to the model's 16 kHz itself.
    const SherpaOnnxOfflineStream* stream = SherpaOnnxCreateOfflineStream(self->_recognizer);
    SherpaOnnxAcceptWaveformOffline(stream, rate, owned->data(), static_cast<int32_t>(owned->size()));
    SherpaOnnxDecodeOfflineStream(self->_recognizer, stream);

    const SherpaOnnxOfflineRecognizerResult* result = SherpaOnnxGetOfflineStreamResult(stream);
    std::string text = result->text != nullptr ? result->text : "";
    std::vector<std::string> tokens;
    std::vector<double> timestamps;
    for (int32_t i = 0; i < result->count; i++) {
      tokens.emplace_back(result->tokens_arr[i]);
      if (result->timestamps != nullptr) timestamps.push_back(result->timestamps[i]);
    }

    SherpaOnnxDestroyOfflineRecognizerResult(result);
    SherpaOnnxDestroyOfflineStream(stream);
    return RecognitionResult(std::move(text), std::move(tokens), std::move(timestamps));
  });
}

} // namespace margelo::nitro::ondeviceai
