#pragma once

#include "HybridOnnxSessionSpec.hpp"

#include <memory>
#include <mutex>
#include <onnxruntime_cxx_api.h>
#include <string>
#include <vector>

namespace margelo::nitro::ondeviceai {

class HybridOnnxSession : public HybridOnnxSessionSpec {
public:
  explicit HybridOnnxSession(std::unique_ptr<Ort::Session> session);

  std::vector<TensorInfo> getInputs() override { return _inputs; }
  std::vector<TensorInfo> getOutputs() override { return _outputs; }

  std::shared_ptr<Promise<std::vector<NamedTensor>>>
  run(const std::vector<NamedTensor>& inputs) override;
  std::vector<NamedTensor> runSync(const std::vector<NamedTensor>& inputs) override;

  void dispose() override;

private:
  /** An input whose bytes are owned by native code, so it can cross threads. */
  struct OwnedInput {
    std::string name;
    TensorType type;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
  };

  std::vector<OwnedInput> copyInputs(const std::vector<NamedTensor>& inputs) const;
  std::vector<NamedTensor> invoke(std::vector<OwnedInput>& inputs);

  std::mutex _mutex;
  std::unique_ptr<Ort::Session> _session;
  std::vector<TensorInfo> _inputs;
  std::vector<TensorInfo> _outputs;
};

} // namespace margelo::nitro::ondeviceai
