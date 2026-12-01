#include "HybridOnnxSession.hpp"
#include "OrtShared.hpp"

#include <NitroModules/ArrayBuffer.hpp>
#include <NitroModules/Promise.hpp>
#include <cstring>
#include <stdexcept>

namespace margelo::nitro::ondeviceai {

namespace {

std::vector<TensorInfo> describe(Ort::Session& session, bool inputs) {
  Ort::AllocatorWithDefaultOptions allocator;
  size_t count = inputs ? session.GetInputCount() : session.GetOutputCount();
  std::vector<TensorInfo> result;
  result.reserve(count);
  for (size_t i = 0; i < count; i++) {
    Ort::AllocatedStringPtr name = inputs ? session.GetInputNameAllocated(i, allocator)
                                          : session.GetOutputNameAllocated(i, allocator);
    Ort::TypeInfo typeInfo = inputs ? session.GetInputTypeInfo(i) : session.GetOutputTypeInfo(i);
    if (typeInfo.GetONNXType() != ONNX_TYPE_TENSOR) {
      throw std::runtime_error(std::string("Model input/output \"") + name.get() +
                               "\" is not a tensor, which is not supported.");
    }
    auto tensorInfo = typeInfo.GetTensorTypeAndShapeInfo();
    std::vector<double> shape;
    for (int64_t dim : tensorInfo.GetShape()) shape.push_back(static_cast<double>(dim));
    result.emplace_back(name.get(), fromOrtType(tensorInfo.GetElementType()), std::move(shape));
  }
  return result;
}

} // namespace

HybridOnnxSession::HybridOnnxSession(std::unique_ptr<Ort::Session> session)
    : HybridObject(TAG), _session(std::move(session)) {
  _inputs = describe(*_session, true);
  _outputs = describe(*_session, false);
}

std::vector<HybridOnnxSession::OwnedInput>
HybridOnnxSession::copyInputs(const std::vector<NamedTensor>& inputs) const {
  std::vector<OwnedInput> owned;
  owned.reserve(inputs.size());
  for (const NamedTensor& tensor : inputs) {
    OwnedInput input{tensor.name, tensor.type, {}, {}};
    size_t elements = 1;
    for (double dim : tensor.shape) {
      if (dim < 0) throw std::invalid_argument("Tensor \"" + tensor.name + "\" has a negative dimension.");
      input.shape.push_back(static_cast<int64_t>(dim));
      elements *= static_cast<size_t>(dim);
    }
    size_t expected = elements * elementSize(tensor.type);
    if (tensor.data->size() != expected) {
      throw std::invalid_argument("Tensor \"" + tensor.name + "\" has " +
                                  std::to_string(tensor.data->size()) + " bytes, but its shape and type need " +
                                  std::to_string(expected) + ".");
    }
    input.bytes.resize(expected);
    if (expected > 0) std::memcpy(input.bytes.data(), tensor.data->data(), expected);
    owned.push_back(std::move(input));
  }
  return owned;
}

std::vector<NamedTensor> HybridOnnxSession::invoke(std::vector<OwnedInput>& inputs) {
  std::lock_guard lock(_mutex);
  if (_session == nullptr) throw std::runtime_error("OnnxSession was disposed.");

  Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::vector<const char*> inputNames;
  std::vector<Ort::Value> inputValues;
  inputNames.reserve(inputs.size());
  inputValues.reserve(inputs.size());
  for (OwnedInput& input : inputs) {
    inputNames.push_back(input.name.c_str());
    inputValues.push_back(Ort::Value::CreateTensor(memory, input.bytes.data(), input.bytes.size(),
                                                   input.shape.data(), input.shape.size(),
                                                   toOrtType(input.type)));
  }

  std::vector<const char*> outputNames;
  outputNames.reserve(_outputs.size());
  for (const TensorInfo& output : _outputs) outputNames.push_back(output.name.c_str());

  std::vector<Ort::Value> outputValues =
      _session->Run(Ort::RunOptions{nullptr}, inputNames.data(), inputValues.data(), inputValues.size(),
                    outputNames.data(), outputNames.size());

  std::vector<NamedTensor> results;
  results.reserve(outputValues.size());
  for (size_t i = 0; i < outputValues.size(); i++) {
    auto info = outputValues[i].GetTensorTypeAndShapeInfo();
    TensorType type = fromOrtType(info.GetElementType());
    std::vector<double> shape;
    for (int64_t dim : info.GetShape()) shape.push_back(static_cast<double>(dim));
    size_t bytes = info.GetElementCount() * elementSize(type);
    auto buffer = ArrayBuffer::allocate(bytes);
    if (bytes > 0) std::memcpy(buffer->data(), outputValues[i].GetTensorRawData(), bytes);
    results.emplace_back(_outputs[i].name, type, std::move(shape), buffer);
  }
  return results;
}

std::vector<NamedTensor> HybridOnnxSession::runSync(const std::vector<NamedTensor>& inputs) {
  auto owned = copyInputs(inputs);
  return invoke(owned);
}

std::shared_ptr<Promise<std::vector<NamedTensor>>>
HybridOnnxSession::run(const std::vector<NamedTensor>& inputs) {
  // Copy on the JS thread: the input ArrayBuffers belong to JS and may be
  // garbage-collected while the background thread runs.
  auto owned = std::make_shared<std::vector<OwnedInput>>(copyInputs(inputs));
  auto self = shared_cast<HybridOnnxSession>();
  return Promise<std::vector<NamedTensor>>::async([self, owned]() { return self->invoke(*owned); });
}

void HybridOnnxSession::dispose() {
  std::lock_guard lock(_mutex);
  _session.reset();
}

} // namespace margelo::nitro::ondeviceai
