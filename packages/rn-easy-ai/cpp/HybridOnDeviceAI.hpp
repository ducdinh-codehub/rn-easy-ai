#pragma once

#include "HybridOnDeviceAISpec.hpp"

namespace margelo::nitro::ondeviceai {

class HybridOnDeviceAI : public HybridOnDeviceAISpec {
public:
  HybridOnDeviceAI() : HybridObject(TAG) {}

  std::string getOnnxRuntimeVersion() override;
  std::vector<ExecutionProvider> getAvailableProviders() override;
  MemoryInfo memoryInfo() override;
  bool excludeFromBackup(const std::string& path) override;

  std::shared_ptr<Promise<std::shared_ptr<HybridOnnxSessionSpec>>>
  createSession(const std::string& modelPath, const SessionOptions& options) override;
  std::shared_ptr<Promise<std::shared_ptr<HybridSpeakerEmbedderSpec>>>
  createSpeakerEmbedder(const std::string& modelPath, double threads) override;
  std::shared_ptr<Promise<std::shared_ptr<HybridOfflineTtsSpec>>>
  createVitsTts(const VitsTtsConfig& config) override;
  std::shared_ptr<Promise<std::shared_ptr<HybridOfflineTtsSpec>>>
  createKokoroTts(const KokoroTtsConfig& config) override;
  std::shared_ptr<Promise<std::shared_ptr<HybridSpeechRecognizerSpec>>>
  createOfflineRecognizer(const OfflineRecognizerConfig& config) override;
  std::shared_ptr<Promise<std::shared_ptr<HybridVoiceActivityDetectorSpec>>>
  createVad(const VadConfig& config) override;
  std::shared_ptr<Promise<ImageTensor>>
  imageToTensor(const std::string& path, const ImageTensorOptions& options) override;
  ImageTensor pixelsToTensor(const std::shared_ptr<ArrayBuffer>& pixels, const PixelsInfo& info,
                             const ImageTensorOptions& options) override;
};

} // namespace margelo::nitro::ondeviceai
