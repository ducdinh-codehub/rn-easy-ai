#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

// Turns an image file into a float32 tensor for a vision model: decode (JPEG/PNG/BMP),
// apply the EXIF rotation, resize, then normalize. Plain C++ with no Nitro types, so it
// can be compiled and tested on its own.

namespace margelo::nitro::ondeviceai::image {

enum class Fit { Stretch, Contain };
enum class Layout { NCHW, NHWC };
enum class Color { RGB, BGR, Gray };

struct Options {
  /** Output size. When only one is set, the other follows the image's aspect ratio. */
  std::optional<int> width;
  std::optional<int> height;
  Fit fit = Fit::Stretch;
  Layout layout = Layout::NCHW;
  Color color = Color::RGB;
  /** Per-channel values applied as `(pixel / 255 - mean) / std`. One value applies to every channel. */
  std::vector<float> mean;
  std::vector<float> std;
  /** Pixel value (0-255) used for the borders added by `Fit::Contain`. */
  float padValue = 0;
};

struct Result {
  std::vector<float> data;
  /** `[1, C, H, W]` or `[1, H, W, C]`. */
  std::array<int64_t, 4> shape;
  /** Image size after the EXIF rotation, before resizing. */
  int sourceWidth;
  int sourceHeight;
  /** Maps image coordinates to tensor coordinates: `x * scaleX + offsetX`. */
  double scaleX;
  double scaleY;
  double offsetX;
  double offsetY;
  /** Top-left of the crop that was used, in upright image pixels (0, 0 without a crop). */
  int cropX = 0;
  int cropY = 0;
};

enum class PixelFormat { RGB, RGBA, BGRA };

/** Raw 8-bit pixels, e.g. a camera frame. */
struct PixelsInfo {
  int width;
  int height;
  /** Bytes from one row to the next, including padding. 0 means no padding. */
  size_t bytesPerRow = 0;
  PixelFormat format = PixelFormat::RGBA;
  /** Degrees (0, 90, 180, 270) to rotate clockwise to make the image upright. */
  int rotation = 0;
  /** Flip horizontally after rotating, e.g. for a front camera. */
  bool mirror = false;
  /**
   * Only use this part of the image, in pixels of the upright (rotated, mirrored) image.
   * A width or height of 0 means the whole image. Clamped to the image.
   */
  int cropX = 0;
  int cropY = 0;
  int cropWidth = 0;
  int cropHeight = 0;
};

/** EXIF orientation (1-8) of a JPEG, or 1 when there is none. */
int exifOrientation(const uint8_t* bytes, size_t size);

/** Decodes an encoded image held in memory. Throws `std::runtime_error` on failure. */
Result fromEncoded(const uint8_t* bytes, size_t size, const Options& options);

/** Processes raw pixels that are already in memory. Doesn't keep a reference to `data`. */
Result fromPixels(const uint8_t* data, size_t size, const PixelsInfo& info, const Options& options);

/** Reads and decodes an image file. Throws `std::runtime_error` on failure. */
Result fromFile(const std::string& path, const Options& options);

} // namespace margelo::nitro::ondeviceai::image
