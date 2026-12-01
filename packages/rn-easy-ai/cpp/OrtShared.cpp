#include "OrtShared.hpp"

#include <stdexcept>

namespace margelo::nitro::ondeviceai {

Ort::Env& ortEnv() {
  static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "OnDeviceAI");
  return env;
}

std::string toFsPath(const std::string& uriOrPath) {
  std::string path = uriOrPath;
  const std::string scheme = "file://";
  if (path.rfind(scheme, 0) == 0) path = path.substr(scheme.size());

  std::string decoded;
  decoded.reserve(path.size());
  for (size_t i = 0; i < path.size(); i++) {
    if (path[i] == '%' && i + 2 < path.size()) {
      decoded.push_back(static_cast<char>(std::stoi(path.substr(i + 1, 2), nullptr, 16)));
      i += 2;
    } else {
      decoded.push_back(path[i]);
    }
  }
  return decoded;
}

ONNXTensorElementDataType toOrtType(TensorType type) {
  switch (type) {
    case TensorType::FLOAT32: return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    case TensorType::FLOAT16: return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    case TensorType::INT64: return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    case TensorType::INT32: return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
    case TensorType::INT8: return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
    case TensorType::UINT8: return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
    case TensorType::BOOL: return ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
  }
  throw std::invalid_argument("Unknown TensorType");
}

TensorType fromOrtType(ONNXTensorElementDataType type) {
  switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return TensorType::FLOAT32;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return TensorType::FLOAT16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return TensorType::INT64;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return TensorType::INT32;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: return TensorType::INT8;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: return TensorType::UINT8;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: return TensorType::BOOL;
    default:
      throw std::runtime_error("Unsupported ONNX tensor element type " +
                               std::to_string(static_cast<int>(type)));
  }
}

size_t elementSize(TensorType type) {
  switch (type) {
    case TensorType::FLOAT32:
    case TensorType::INT32: return 4;
    case TensorType::INT64: return 8;
    case TensorType::FLOAT16: return 2;
    case TensorType::INT8:
    case TensorType::UINT8:
    case TensorType::BOOL: return 1;
  }
  throw std::invalid_argument("Unknown TensorType");
}

std::vector<ExecutionProvider> availableProviders() {
  std::vector<ExecutionProvider> result;
  for (const std::string& name : Ort::GetAvailableProviders()) {
    if (name == "CPUExecutionProvider") result.push_back(ExecutionProvider::CPU);
    else if (name == "XnnpackExecutionProvider") result.push_back(ExecutionProvider::XNNPACK);
    else if (name == "CoreMLExecutionProvider") result.push_back(ExecutionProvider::COREML);
    else if (name == "NnapiExecutionProvider") result.push_back(ExecutionProvider::NNAPI);
  }
  return result;
}

} // namespace margelo::nitro::ondeviceai
