#include "CameraDetector.hpp"
#include "ImageDecoder.hpp"
#include "OrtShared.hpp"

#include <algorithm>
#include <chrono>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace margelo::nitro::ondeviceai {

namespace {

struct Detector {
  std::unique_ptr<Ort::Session> session;
  int inputSize;
  std::mutex mutex; // one frame at a time per detector
};

std::mutex registryMutex;
std::unordered_map<int64_t, std::shared_ptr<Detector>> registry;
int64_t nextHandle = 1;

std::shared_ptr<Detector> find(int64_t handle) {
  std::lock_guard lock(registryMutex);
  auto it = registry.find(handle);
  return it == registry.end() ? nullptr : it->second;
}

} // namespace

int64_t cameraDetectorCreate(const std::string& modelPath, int inputSize, int threads, std::string& error) {
  try {
    Ort::SessionOptions options;
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    // ORT 1.27 on iOS needs 2+ threads for some models (see HybridOnDeviceAI.cpp).
    options.SetIntraOpNumThreads(std::clamp(threads, 2, 8));
    auto detector = std::make_shared<Detector>();
    detector->session = std::make_unique<Ort::Session>(ortEnv(), toFsPath(modelPath).c_str(), options);
    detector->inputSize = inputSize;
    std::lock_guard lock(registryMutex);
    int64_t handle = nextHandle++;
    registry[handle] = std::move(detector);
    return handle;
  } catch (const std::exception& e) {
    error = std::string("Could not load the detection model: ") + e.what();
    return 0;
  }
}

CameraDetectionResult cameraDetectorRun(int64_t handle, const uint8_t* pixels, size_t size, int width, int height,
                                        size_t bytesPerRow, CameraPixelFormat format, int rotation, bool mirror,
                                        float threshold, int maxResults, int cropX, int cropY, int cropWidth,
                                        int cropHeight) {
  CameraDetectionResult result{{}, 0, 0, 0, ""};
  std::shared_ptr<Detector> detector = find(handle);
  if (!detector) {
    result.error = "The detector was destroyed.";
    return result;
  }
  try {
    auto started = std::chrono::steady_clock::now();
    std::lock_guard lock(detector->mutex);

    image::PixelsInfo info;
    info.width = width;
    info.height = height;
    info.bytesPerRow = bytesPerRow;
    info.format = static_cast<image::PixelFormat>(static_cast<int>(format));
    info.rotation = rotation;
    info.mirror = mirror;
    info.cropX = cropX;
    info.cropY = cropY;
    info.cropWidth = cropWidth;
    info.cropHeight = cropHeight;
    image::Options options;
    options.width = detector->inputSize;
    options.height = detector->inputSize;
    image::Result img = image::fromPixels(pixels, size, info, options);
    bool sideways = rotation == 90 || rotation == 270;
    result.frameWidth = sideways ? height : width;
    result.frameHeight = sideways ? width : height;

    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    int64_t sizes[2] = {img.sourceWidth, img.sourceHeight};
    int64_t sizesShape[2] = {1, 2};
    Ort::Value inputs[2] = {
        Ort::Value::CreateTensor<float>(memory, img.data.data(), img.data.size(), img.shape.data(), img.shape.size()),
        Ort::Value::CreateTensor<int64_t>(memory, sizes, 2, sizesShape, 2),
    };
    const char* inputNames[2] = {"images", "orig_target_sizes"};
    const char* outputNames[3] = {"labels", "boxes", "scores"};
    std::vector<Ort::Value> outputs = detector->session->Run(Ort::RunOptions{nullptr}, inputNames, inputs, 2,
                                                             outputNames, 3);

    const int64_t* labels = outputs[0].GetTensorData<int64_t>();
    const float* boxes = outputs[1].GetTensorData<float>();
    const float* scores = outputs[2].GetTensorData<float>();
    size_t count = outputs[2].GetTensorTypeAndShapeInfo().GetElementCount();
    float maxX = static_cast<float>(img.sourceWidth);
    float maxY = static_cast<float>(img.sourceHeight);
    for (size_t i = 0; i < count; i++) {
      if (!(scores[i] >= threshold)) continue;
      float x1 = std::clamp(boxes[i * 4], 0.0f, maxX);
      float y1 = std::clamp(boxes[i * 4 + 1], 0.0f, maxY);
      float x2 = std::clamp(boxes[i * 4 + 2], 0.0f, maxX);
      float y2 = std::clamp(boxes[i * 4 + 3], 0.0f, maxY);
      if (x2 <= x1 || y2 <= y1) continue;
      // The model saw only the crop: move boxes back into whole-frame pixels.
      result.detections.push_back({static_cast<int>(labels[i]), scores[i], x1 + img.cropX, y1 + img.cropY, x2 - x1,
                                   y2 - y1});
    }
    std::sort(result.detections.begin(), result.detections.end(),
              [](const CameraDetection& a, const CameraDetection& b) { return a.score > b.score; });
    if (maxResults > 0 && static_cast<int>(result.detections.size()) > maxResults) {
      result.detections.resize(maxResults);
    }
    result.milliseconds =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  } catch (const std::exception& e) {
    result.error = e.what();
    result.detections.clear();
  }
  return result;
}

void cameraDetectorDestroy(int64_t handle) {
  std::shared_ptr<Detector> detector;
  {
    std::lock_guard lock(registryMutex);
    auto it = registry.find(handle);
    if (it == registry.end()) return;
    detector = std::move(it->second);
    registry.erase(it);
  }
  // Wait for a frame that is still running, then free the session outside the registry lock.
  std::lock_guard lock(detector->mutex);
}

} // namespace margelo::nitro::ondeviceai
