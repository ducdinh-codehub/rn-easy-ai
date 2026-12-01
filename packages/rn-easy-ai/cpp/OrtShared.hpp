#pragma once

#include "ExecutionProvider.hpp"
#include "TensorType.hpp"

#include <onnxruntime_cxx_api.h>
#include <string>
#include <vector>

namespace margelo::nitro::ondeviceai {

/** One process-wide ORT environment. sherpa-onnx uses the same runtime library. */
Ort::Env& ortEnv();

/** "file:///a/b.onnx" -> "/a/b.onnx", percent-decoded. Plain paths pass through. */
std::string toFsPath(const std::string& uriOrPath);

ONNXTensorElementDataType toOrtType(TensorType type);
TensorType fromOrtType(ONNXTensorElementDataType type);
size_t elementSize(TensorType type);

std::vector<ExecutionProvider> availableProviders();

} // namespace margelo::nitro::ondeviceai
