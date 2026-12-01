#include "HybridOfflineTts.hpp"

#include <NitroModules/ArrayBuffer.hpp>
#include <NitroModules/Promise.hpp>
#include <cstring>
#include <stdexcept>

namespace margelo::nitro::ondeviceai {

HybridOfflineTts::HybridOfflineTts(const SherpaOnnxOfflineTts* tts)
    : HybridObject(TAG), _tts(tts), _sampleRate(SherpaOnnxOfflineTtsSampleRate(tts)),
      _numSpeakers(SherpaOnnxOfflineTtsNumSpeakers(tts)) {}

HybridOfflineTts::~HybridOfflineTts() {
  dispose();
}

void HybridOfflineTts::dispose() {
  std::lock_guard lock(_mutex);
  if (_tts != nullptr) {
    SherpaOnnxDestroyOfflineTts(_tts);
    _tts = nullptr;
  }
}

std::shared_ptr<Promise<GeneratedAudio>> HybridOfflineTts::generate(const std::string& text,
                                                                    double speakerId, double speed) {
  auto self = shared_cast<HybridOfflineTts>();
  return Promise<GeneratedAudio>::async([self, text, speakerId, speed]() {
    std::lock_guard lock(self->_mutex);
    if (self->_tts == nullptr) throw std::runtime_error("OfflineTts was disposed.");

    SherpaOnnxGenerationConfig config;
    std::memset(&config, 0, sizeof(config));
    config.sid = static_cast<int32_t>(speakerId);
    config.speed = static_cast<float>(speed);
    config.silence_scale = 0.2f;

    const SherpaOnnxGeneratedAudio* audio =
        SherpaOnnxOfflineTtsGenerateWithConfig(self->_tts, text.c_str(), &config, nullptr, nullptr);
    if (audio == nullptr) throw std::runtime_error("Speech generation failed.");

    size_t bytes = static_cast<size_t>(audio->n) * sizeof(float);
    auto samples = ArrayBuffer::allocate(bytes);
    if (bytes > 0) std::memcpy(samples->data(), audio->samples, bytes);
    double sampleRate = audio->sample_rate;
    SherpaOnnxDestroyOfflineTtsGeneratedAudio(audio);
    return GeneratedAudio(samples, sampleRate);
  });
}

} // namespace margelo::nitro::ondeviceai
