#pragma once

#include "HybridOfflineTtsSpec.hpp"

#include <mutex>
#include <sherpa-onnx/c-api/c-api.h>

namespace margelo::nitro::ondeviceai {

class HybridOfflineTts : public HybridOfflineTtsSpec {
public:
  explicit HybridOfflineTts(const SherpaOnnxOfflineTts* tts);
  ~HybridOfflineTts() override;

  double getSampleRate() override { return _sampleRate; }
  double getNumSpeakers() override { return _numSpeakers; }
  std::shared_ptr<Promise<GeneratedAudio>> generate(const std::string& text, double speakerId,
                                                    double speed) override;

  void dispose() override;

private:
  std::mutex _mutex;
  const SherpaOnnxOfflineTts* _tts;
  double _sampleRate;
  double _numSpeakers;
};

} // namespace margelo::nitro::ondeviceai
