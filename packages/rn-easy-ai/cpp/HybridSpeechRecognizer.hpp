#pragma once

#include "HybridSpeechRecognizerSpec.hpp"

#include <mutex>
#include <sherpa-onnx/c-api/c-api.h>

namespace margelo::nitro::ondeviceai {

class HybridSpeechRecognizer : public HybridSpeechRecognizerSpec {
public:
  explicit HybridSpeechRecognizer(const SherpaOnnxOfflineRecognizer* recognizer);
  ~HybridSpeechRecognizer() override;

  std::shared_ptr<Promise<RecognitionResult>> transcribe(const std::shared_ptr<ArrayBuffer>& samples,
                                                         double sampleRate) override;

  void dispose() override;

private:
  std::mutex _mutex;
  const SherpaOnnxOfflineRecognizer* _recognizer;
};

} // namespace margelo::nitro::ondeviceai
