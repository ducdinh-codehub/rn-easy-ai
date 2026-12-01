#include "HybridSpeakerEmbedder.hpp"
#include "OrtShared.hpp"

#include <NitroModules/ArrayBuffer.hpp>
#include <NitroModules/Promise.hpp>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace margelo::nitro::ondeviceai {

HybridSpeakerEmbedder::HybridSpeakerEmbedder(const SherpaOnnxSpeakerEmbeddingExtractor* extractor)
    : HybridObject(TAG), _extractor(extractor),
      _dim(static_cast<double>(SherpaOnnxSpeakerEmbeddingExtractorDim(extractor))) {}

HybridSpeakerEmbedder::~HybridSpeakerEmbedder() {
  dispose();
}

void HybridSpeakerEmbedder::dispose() {
  std::lock_guard lock(_mutex);
  if (_extractor != nullptr) {
    SherpaOnnxDestroySpeakerEmbeddingExtractor(_extractor);
    _extractor = nullptr;
  }
}

std::shared_ptr<ArrayBuffer> HybridSpeakerEmbedder::compute(const float* samples, size_t count,
                                                            int32_t sampleRate) {
  std::lock_guard lock(_mutex);
  if (_extractor == nullptr) throw std::runtime_error("SpeakerEmbedder was disposed.");

  const SherpaOnnxOnlineStream* stream = SherpaOnnxSpeakerEmbeddingExtractorCreateStream(_extractor);
  SherpaOnnxOnlineStreamAcceptWaveform(stream, sampleRate, samples, static_cast<int32_t>(count));
  SherpaOnnxOnlineStreamInputFinished(stream);

  if (!SherpaOnnxSpeakerEmbeddingExtractorIsReady(_extractor, stream)) {
    SherpaOnnxDestroyOnlineStream(stream);
    throw std::runtime_error("Audio is too short to compute a speaker embedding.");
  }

  const float* embedding = SherpaOnnxSpeakerEmbeddingExtractorComputeEmbedding(_extractor, stream);
  size_t bytes = static_cast<size_t>(_dim) * sizeof(float);
  auto result = ArrayBuffer::allocate(bytes);
  std::memcpy(result->data(), embedding, bytes);

  SherpaOnnxSpeakerEmbeddingExtractorDestroyEmbedding(embedding);
  SherpaOnnxDestroyOnlineStream(stream);
  return result;
}

std::shared_ptr<Promise<std::shared_ptr<ArrayBuffer>>>
HybridSpeakerEmbedder::embed(const std::shared_ptr<ArrayBuffer>& samples, double sampleRate) {
  // Copy on the JS thread, the JS-owned buffer may be collected meanwhile.
  size_t count = samples->size() / sizeof(float);
  auto owned = std::make_shared<std::vector<float>>(count);
  std::memcpy(owned->data(), samples->data(), count * sizeof(float));

  auto self = shared_cast<HybridSpeakerEmbedder>();
  auto rate = static_cast<int32_t>(sampleRate);
  return Promise<std::shared_ptr<ArrayBuffer>>::async(
      [self, owned, rate]() { return self->compute(owned->data(), owned->size(), rate); });
}

std::shared_ptr<Promise<std::shared_ptr<ArrayBuffer>>>
HybridSpeakerEmbedder::embedFile(const std::string& wavPath) {
  auto self = shared_cast<HybridSpeakerEmbedder>();
  std::string path = toFsPath(wavPath);
  return Promise<std::shared_ptr<ArrayBuffer>>::async([self, path]() {
    const SherpaOnnxWave* wave = SherpaOnnxReadWave(path.c_str());
    if (wave == nullptr) throw std::runtime_error("Could not read WAV file: " + path);
    try {
      auto result = self->compute(wave->samples, static_cast<size_t>(wave->num_samples), wave->sample_rate);
      SherpaOnnxFreeWave(wave);
      return result;
    } catch (...) {
      SherpaOnnxFreeWave(wave);
      throw;
    }
  });
}

} // namespace margelo::nitro::ondeviceai
