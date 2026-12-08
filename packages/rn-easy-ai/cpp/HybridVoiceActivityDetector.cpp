#include "HybridVoiceActivityDetector.hpp"

#include <NitroModules/ArrayBuffer.hpp>
#include <NitroModules/Promise.hpp>
#include <cstring>
#include <stdexcept>

namespace margelo::nitro::ondeviceai {

HybridVoiceActivityDetector::HybridVoiceActivityDetector(const SherpaOnnxVoiceActivityDetector* vad,
                                                         int32_t windowSize)
    : HybridObject(TAG), _vad(vad), _windowSize(windowSize) {}

HybridVoiceActivityDetector::~HybridVoiceActivityDetector() {
  dispose();
}

void HybridVoiceActivityDetector::dispose() {
  std::lock_guard lock(_mutex);
  if (_vad != nullptr) {
    SherpaOnnxDestroyVoiceActivityDetector(_vad);
    _vad = nullptr;
  }
}

std::vector<SpeechSegment> HybridVoiceActivityDetector::popSegments() {
  std::vector<SpeechSegment> segments;
  while (!SherpaOnnxVoiceActivityDetectorEmpty(_vad)) {
    const SherpaOnnxSpeechSegment* segment = SherpaOnnxVoiceActivityDetectorFront(_vad);
    size_t bytes = static_cast<size_t>(segment->n) * sizeof(float);
    auto samples = ArrayBuffer::allocate(bytes);
    if (bytes > 0) std::memcpy(samples->data(), segment->samples, bytes);
    segments.emplace_back(static_cast<double>(segment->start), samples);
    SherpaOnnxDestroySpeechSegment(segment);
    SherpaOnnxVoiceActivityDetectorPop(_vad);
  }
  return segments;
}

std::shared_ptr<Promise<std::vector<SpeechSegment>>>
HybridVoiceActivityDetector::accept(const std::shared_ptr<ArrayBuffer>& samples) {
  // Copy on the JS thread, the JS-owned buffer may be collected meanwhile.
  size_t count = samples->size() / sizeof(float);
  auto owned = std::make_shared<std::vector<float>>(count);
  std::memcpy(owned->data(), samples->data(), count * sizeof(float));

  auto self = shared_cast<HybridVoiceActivityDetector>();
  return Promise<std::vector<SpeechSegment>>::async([self, owned]() {
    std::lock_guard lock(self->_mutex);
    if (self->_vad == nullptr) throw std::runtime_error("VoiceActivityDetector was disposed.");

    std::vector<float>& pending = self->_pending;
    pending.insert(pending.end(), owned->begin(), owned->end());
    size_t offset = 0;
    size_t window = static_cast<size_t>(self->_windowSize);
    while (pending.size() - offset >= window) {
      SherpaOnnxVoiceActivityDetectorAcceptWaveform(self->_vad, pending.data() + offset, self->_windowSize);
      offset += window;
    }
    pending.erase(pending.begin(), pending.begin() + static_cast<std::ptrdiff_t>(offset));

    self->_isSpeech = SherpaOnnxVoiceActivityDetectorDetected(self->_vad) != 0;
    return self->popSegments();
  });
}

std::shared_ptr<Promise<std::vector<SpeechSegment>>> HybridVoiceActivityDetector::flush() {
  auto self = shared_cast<HybridVoiceActivityDetector>();
  return Promise<std::vector<SpeechSegment>>::async([self]() {
    std::lock_guard lock(self->_mutex);
    if (self->_vad == nullptr) throw std::runtime_error("VoiceActivityDetector was disposed.");

    // The leftover is shorter than one window (32 ms), too short to matter.
    self->_pending.clear();
    SherpaOnnxVoiceActivityDetectorFlush(self->_vad);
    self->_isSpeech = false;
    return self->popSegments();
  });
}

void HybridVoiceActivityDetector::reset() {
  std::lock_guard lock(_mutex);
  if (_vad == nullptr) return;
  _pending.clear();
  SherpaOnnxVoiceActivityDetectorReset(_vad);
  _isSpeech = false;
}

} // namespace margelo::nitro::ondeviceai
