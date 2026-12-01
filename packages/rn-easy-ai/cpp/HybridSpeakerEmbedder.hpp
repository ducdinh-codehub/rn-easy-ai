#pragma once

#include "HybridSpeakerEmbedderSpec.hpp"

#include <mutex>
#include <sherpa-onnx/c-api/c-api.h>

namespace margelo::nitro::ondeviceai {

class HybridSpeakerEmbedder : public HybridSpeakerEmbedderSpec {
public:
  explicit HybridSpeakerEmbedder(const SherpaOnnxSpeakerEmbeddingExtractor* extractor);
  ~HybridSpeakerEmbedder() override;

  double getDim() override { return _dim; }
  std::shared_ptr<Promise<std::shared_ptr<ArrayBuffer>>>
  embed(const std::shared_ptr<ArrayBuffer>& samples, double sampleRate) override;
  std::shared_ptr<Promise<std::shared_ptr<ArrayBuffer>>> embedFile(const std::string& wavPath) override;

  void dispose() override;

private:
  std::shared_ptr<ArrayBuffer> compute(const float* samples, size_t count, int32_t sampleRate);

  std::mutex _mutex;
  const SherpaOnnxSpeakerEmbeddingExtractor* _extractor;
  double _dim;
};

} // namespace margelo::nitro::ondeviceai
