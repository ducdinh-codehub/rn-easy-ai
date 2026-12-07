#pragma once

// Object detection on camera frames, called from the native camera views (Swift on iOS,
// Kotlin through JNI on Android). Only plain types cross this boundary, and no function
// throws: Swift can't catch C++ exceptions, so errors come back in `error`.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace margelo::nitro::ondeviceai {

struct CameraDetection {
  int labelId;
  float score;
  /** In pixels of the upright frame. */
  float x;
  float y;
  float width;
  float height;
};

struct CameraDetectionResult {
  std::vector<CameraDetection> detections;
  /** Size of the upright frame the boxes refer to. */
  int frameWidth;
  int frameHeight;
  /** Time spent in preprocessing + the model, in milliseconds. */
  double milliseconds;
  /** Empty on success. */
  std::string error;
};

/** Pixel byte order, matching image::PixelFormat. */
enum class CameraPixelFormat : int { RGB = 0, RGBA = 1, BGRA = 2 };

/**
 * Loads a D-FINE-style detector (inputs `images` + `orig_target_sizes`, outputs `labels`,
 * `boxes`, `scores`). Returns a handle > 0, or 0 on failure with the reason in `error`.
 */
int64_t cameraDetectorCreate(const std::string& modelPath, int inputSize, int threads, std::string& error);

/**
 * Runs the detector on one frame. Safe to call from any thread; calls on one handle are
 * serialized. With a crop (in upright frame pixels; width or height 0 = whole frame) only that
 * part is searched, at full model resolution. Boxes are always in whole-frame pixels.
 */
CameraDetectionResult cameraDetectorRun(int64_t handle, const uint8_t* pixels, size_t size, int width, int height,
                                        size_t bytesPerRow, CameraPixelFormat format, int rotation, bool mirror,
                                        float threshold, int maxResults, int cropX, int cropY, int cropWidth,
                                        int cropHeight);

/** Frees the detector. Unknown handles are ignored. */
void cameraDetectorDestroy(int64_t handle);

} // namespace margelo::nitro::ondeviceai
