#pragma once

#include "HybridVoiceActivityDetectorSpec.hpp"

#include <atomic>
#include <mutex>
#include <sherpa-onnx/c-api/c-api.h>
#include <vector>

namespace margelo::nitro::ondeviceai {

class HybridVoiceActivityDetector : public HybridVoiceActivityDetectorSpec {
public:
  HybridVoiceActivityDetector(const SherpaOnnxVoiceActivityDetector* vad, int32_t windowSize);
  ~HybridVoiceActivityDetector() override;

  bool getIsSpeech() override { return _isSpeech; }
  std::shared_ptr<Promise<std::vector<SpeechSegment>>> accept(const std::shared_ptr<ArrayBuffer>& samples) override;
  std::shared_ptr<Promise<std::vector<SpeechSegment>>> flush() override;
  void reset() override;

  void dispose() override;

private:
  /** Moves the finished segments out of the detector. Call with `_mutex` held. */
  std::vector<SpeechSegment> popSegments();

  std::mutex _mutex;
  const SherpaOnnxVoiceActivityDetector* _vad;
  const int32_t _windowSize;
  /** Samples not yet fed, because the detector takes whole windows. */
  std::vector<float> _pending;
  std::atomic<bool> _isSpeech{false};
};

} // namespace margelo::nitro::ondeviceai
