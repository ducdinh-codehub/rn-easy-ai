#include "ImageDecoder.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>

// Static, so other libraries in the app that also bundle stb_image can't clash with ours.
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_NO_STDIO
#define STBI_FAILURE_USERMSG
// 16384 px per side covers 200 MP photos, and stops a malformed header from asking for gigabytes.
#define STBI_MAX_DIMENSIONS (1 << 14)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wsign-compare"
#pragma clang diagnostic ignored "-Wimplicit-fallthrough"
#include "stb/stb_image.h"
#pragma clang diagnostic pop

namespace margelo::nitro::ondeviceai::image {

namespace {

constexpr int kMaxOutputSide = 4096;

uint16_t read16(const uint8_t* p, bool littleEndian) {
  return littleEndian ? static_cast<uint16_t>(p[0] | (p[1] << 8)) : static_cast<uint16_t>((p[0] << 8) | p[1]);
}

uint32_t read32(const uint8_t* p, bool littleEndian) {
  return littleEndian ? static_cast<uint32_t>(p[0] | (p[1] << 8) | (p[2] << 16) | (static_cast<uint32_t>(p[3]) << 24))
                      : static_cast<uint32_t>((static_cast<uint32_t>(p[0]) << 24) | (p[1] << 16) | (p[2] << 8) | p[3]);
}

/** Orientation tag from a TIFF block (the payload of a JPEG's Exif segment), or 1. */
int orientationFromTiff(const uint8_t* tiff, size_t size) {
  if (size < 8) return 1;
  bool littleEndian;
  if (tiff[0] == 'I' && tiff[1] == 'I') littleEndian = true;
  else if (tiff[0] == 'M' && tiff[1] == 'M') littleEndian = false;
  else return 1;
  if (read16(tiff + 2, littleEndian) != 42) return 1;

  uint32_t ifd = read32(tiff + 4, littleEndian);
  if (ifd > size - 2) return 1;
  uint16_t entries = read16(tiff + ifd, littleEndian);
  for (uint32_t i = 0; i < entries; i++) {
    size_t entry = ifd + 2 + static_cast<size_t>(i) * 12;
    if (entry + 12 > size) return 1;
    if (read16(tiff + entry, littleEndian) == 0x0112) {
      int value = read16(tiff + entry + 8, littleEndian);
      return value >= 1 && value <= 8 ? value : 1;
    }
  }
  return 1;
}

/**
 * For every output pixel, the source pixels it reads and their weights. This is PIL's
 * antialiased bilinear filter: when shrinking, the triangle widens to cover every source
 * pixel, so a 4000 px photo resized to 640 px doesn't alias. Models are usually trained on
 * images resized this way.
 */
struct Weights {
  std::vector<int> first;
  std::vector<int> count;
  std::vector<float> values; // `maxCount` per output pixel
  int maxCount;
};

Weights resampleWeights(int inSize, int outSize) {
  double scale = static_cast<double>(inSize) / outSize;
  double filterScale = std::max(scale, 1.0);
  double support = filterScale; // bilinear support is 1
  Weights w;
  w.maxCount = static_cast<int>(std::ceil(support)) * 2 + 1;
  w.first.resize(outSize);
  w.count.resize(outSize);
  w.values.assign(static_cast<size_t>(outSize) * w.maxCount, 0.0f);
  for (int o = 0; o < outSize; o++) {
    double center = (o + 0.5) * scale;
    int lo = std::max(static_cast<int>(center - support + 0.5), 0);
    int hi = std::min(static_cast<int>(center + support + 0.5), inSize);
    int n = std::min(hi - lo, w.maxCount);
    float* values = &w.values[static_cast<size_t>(o) * w.maxCount];
    double total = 0;
    for (int k = 0; k < n; k++) {
      double t = std::abs((lo + k - center + 0.5) / filterScale);
      double v = t < 1.0 ? 1.0 - t : 0.0;
      values[k] = static_cast<float>(v);
      total += v;
    }
    if (total > 0) {
      for (int k = 0; k < n; k++) values[k] = static_cast<float>(values[k] / total);
    }
    w.first[o] = lo;
    w.count[o] = n;
  }
  return w;
}

/** 8-bit pixels in memory: any channel order, any row padding. */
struct Pixels {
  const uint8_t* data;
  int width;
  int height;
  size_t bytesPerRow;
  int bytesPerPixel;
  int r, g, b; // byte offset of each channel within a pixel
};

/** Resizes pixels to `outW` x `outH` RGB floats in 0-255. */
std::vector<float> resize(const Pixels& in, int outW, int outH) {
  // Horizontal pass first: it shrinks every row before the vertical pass touches them.
  Weights wx = resampleWeights(in.width, outW);
  std::vector<float> rows(static_cast<size_t>(in.height) * outW * 3);
  for (int y = 0; y < in.height; y++) {
    const uint8_t* src = in.data + static_cast<size_t>(y) * in.bytesPerRow;
    float* dst = &rows[static_cast<size_t>(y) * outW * 3];
    for (int x = 0; x < outW; x++) {
      const float* weights = &wx.values[static_cast<size_t>(x) * wx.maxCount];
      float r = 0, g = 0, b = 0;
      for (int k = 0; k < wx.count[x]; k++) {
        const uint8_t* p = src + static_cast<size_t>(wx.first[x] + k) * in.bytesPerPixel;
        r += p[in.r] * weights[k];
        g += p[in.g] * weights[k];
        b += p[in.b] * weights[k];
      }
      dst[x * 3] = r;
      dst[x * 3 + 1] = g;
      dst[x * 3 + 2] = b;
    }
  }

  Weights wy = resampleWeights(in.height, outH);
  std::vector<float> out(static_cast<size_t>(outH) * outW * 3, 0.0f);
  size_t rowSize = static_cast<size_t>(outW) * 3;
  for (int y = 0; y < outH; y++) {
    const float* weights = &wy.values[static_cast<size_t>(y) * wy.maxCount];
    float* dst = &out[y * rowSize];
    for (int k = 0; k < wy.count[y]; k++) {
      const float* src = &rows[static_cast<size_t>(wy.first[y] + k) * rowSize];
      for (size_t i = 0; i < rowSize; i++) dst[i] += src[i] * weights[k];
    }
  }
  return out;
}

/**
 * Where pixel (x, y) of the upright image is stored, for an image stored at `w` x `h`
 * with EXIF orientation `orientation`.
 */
inline void storedPosition(int orientation, int x, int y, int w, int h, int& sx, int& sy) {
  switch (orientation) {
    case 2: sx = w - 1 - x; sy = y; break;
    case 3: sx = w - 1 - x; sy = h - 1 - y; break;
    case 4: sx = x; sy = h - 1 - y; break;
    case 5: sx = y; sy = x; break;
    case 6: sx = y; sy = h - 1 - x; break;
    case 7: sx = w - 1 - y; sy = h - 1 - x; break;
    case 8: sx = w - 1 - y; sy = x; break;
    default: sx = x; sy = y; break;
  }
}

std::vector<float> perChannel(const std::vector<float>& values, int channels, float fallback, const char* name) {
  if (values.empty()) return std::vector<float>(channels, fallback);
  if (values.size() == 1) return std::vector<float>(channels, values[0]);
  if (static_cast<int>(values.size()) == channels) return values;
  throw std::invalid_argument(std::string(name) + " needs 1 or " + std::to_string(channels) + " values, got " +
                              std::to_string(values.size()) + ".");
}

int checkedSide(int value, const char* name) {
  if (value < 1 || value > kMaxOutputSide) {
    throw std::invalid_argument(std::string(name) + " must be between 1 and " + std::to_string(kMaxOutputSide) +
                                ", got " + std::to_string(value) + ".");
  }
  return value;
}

} // namespace

int exifOrientation(const uint8_t* bytes, size_t size) {
  if (size < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8) return 1;
  size_t pos = 2;
  while (pos + 4 <= size) {
    if (bytes[pos] != 0xFF) return 1;
    uint8_t marker = bytes[pos + 1];
    if (marker == 0xFF) { pos++; continue; } // padding before a marker
    if (marker == 0xDA || marker == 0xD9) return 1; // image data starts: no Exif before it
    size_t length = read16(bytes + pos + 2, false);
    if (length < 2 || pos + 2 + length > size) return 1;
    const uint8_t* segment = bytes + pos + 4;
    size_t segmentSize = length - 2;
    if (marker == 0xE1 && segmentSize >= 6 && std::equal(segment, segment + 6, "Exif\0\0")) {
      return orientationFromTiff(segment + 6, segmentSize - 6);
    }
    pos += 2 + length;
  }
  return 1;
}

namespace {

/**
 * The shared pipeline: resize in the stored orientation, then rotate (EXIF `orientation`),
 * pad and normalize while writing the tensor.
 */
Result process(const Pixels& pixels, int orientation, const Options& options) {
  if (!options.width && !options.height) throw std::invalid_argument("Set width, height or both.");
  int storedW = pixels.width, storedH = pixels.height;
  bool swapsSides = orientation >= 5;
  int uprightW = swapsSides ? storedH : storedW;
  int uprightH = swapsSides ? storedW : storedH;

  int outW = options.width ? checkedSide(*options.width, "width")
                           : std::max(1, static_cast<int>(std::lround(static_cast<double>(uprightW) * *options.height / uprightH)));
  int outH = options.height ? checkedSide(*options.height, "height")
                            : std::max(1, static_cast<int>(std::lround(static_cast<double>(uprightH) * outW / uprightW)));
  checkedSide(outW, "width");
  checkedSide(outH, "height");

  // The part of the output the image covers. Contain keeps the aspect ratio and centers it.
  int contentW = outW, contentH = outH, offsetX = 0, offsetY = 0;
  if (options.fit == Fit::Contain) {
    double scale = std::min(static_cast<double>(outW) / uprightW, static_cast<double>(outH) / uprightH);
    contentW = std::clamp(static_cast<int>(std::lround(uprightW * scale)), 1, outW);
    contentH = std::clamp(static_cast<int>(std::lround(uprightH * scale)), 1, outH);
    offsetX = (outW - contentW) / 2;
    offsetY = (outH - contentH) / 2;
  }

  // Resize in the stored orientation, then rotate the small result while writing the tensor.
  int resizedW = swapsSides ? contentH : contentW;
  int resizedH = swapsSides ? contentW : contentH;
  std::vector<float> resized = resize(pixels, resizedW, resizedH);

  int channels = options.color == Color::Gray ? 1 : 3;
  std::vector<float> mean = perChannel(options.mean, channels, 0.0f, "mean");
  std::vector<float> stdev = perChannel(options.std, channels, 1.0f, "std");
  for (float s : stdev) {
    if (s == 0) throw std::invalid_argument("std values must not be 0.");
  }

  Result result;
  result.data.resize(static_cast<size_t>(outW) * outH * channels);
  result.sourceWidth = uprightW;
  result.sourceHeight = uprightH;
  result.scaleX = static_cast<double>(contentW) / uprightW;
  result.scaleY = static_cast<double>(contentH) / uprightH;
  result.offsetX = offsetX;
  result.offsetY = offsetY;
  bool nchw = options.layout == Layout::NCHW;
  result.shape = nchw ? std::array<int64_t, 4>{1, channels, outH, outW} : std::array<int64_t, 4>{1, outH, outW, channels};

  size_t plane = static_cast<size_t>(outW) * outH;
  auto write = [&](int x, int y, int c, float pixel) {
    float value = (pixel / 255.0f - mean[c]) / stdev[c];
    size_t at = nchw ? c * plane + static_cast<size_t>(y) * outW + x : (static_cast<size_t>(y) * outW + x) * channels + c;
    result.data[at] = value;
  };

  for (int y = 0; y < outH; y++) {
    for (int x = 0; x < outW; x++) {
      int cx = x - offsetX, cy = y - offsetY;
      if (cx < 0 || cy < 0 || cx >= contentW || cy >= contentH) {
        for (int c = 0; c < channels; c++) write(x, y, c, options.padValue);
        continue;
      }
      int sx, sy;
      storedPosition(orientation, cx, cy, resizedW, resizedH, sx, sy);
      const float* rgb = &resized[(static_cast<size_t>(sy) * resizedW + sx) * 3];
      switch (options.color) {
        case Color::RGB:
          write(x, y, 0, rgb[0]);
          write(x, y, 1, rgb[1]);
          write(x, y, 2, rgb[2]);
          break;
        case Color::BGR:
          write(x, y, 0, rgb[2]);
          write(x, y, 1, rgb[1]);
          write(x, y, 2, rgb[0]);
          break;
        case Color::Gray:
          // ITU-R 601 luma, the same weights PIL's "L" mode and OpenCV use.
          write(x, y, 0, 0.299f * rgb[0] + 0.587f * rgb[1] + 0.114f * rgb[2]);
          break;
      }
    }
  }
  return result;
}

} // namespace

Result fromEncoded(const uint8_t* bytes, size_t size, const Options& options) {
  if (!options.width && !options.height) throw std::invalid_argument("Set width, height or both.");
  int width = 0, height = 0, channelsInFile = 0;
  std::unique_ptr<uint8_t, decltype(&stbi_image_free)> decoded(
      stbi_load_from_memory(bytes, static_cast<int>(size), &width, &height, &channelsInFile, 3), stbi_image_free);
  if (!decoded) {
    throw std::runtime_error(std::string("Could not decode the image (JPEG, PNG and BMP are supported): ") +
                             stbi_failure_reason());
  }
  Pixels pixels{decoded.get(), width, height, static_cast<size_t>(width) * 3, 3, 0, 1, 2};
  return process(pixels, exifOrientation(bytes, size), options);
}

Result fromPixels(const uint8_t* data, size_t size, const PixelsInfo& info, const Options& options) {
  if (info.width < 1 || info.height < 1) throw std::invalid_argument("Pixel width and height must be positive.");
  int bytesPerPixel = info.format == PixelFormat::RGB ? 3 : 4;
  size_t rowBytes = static_cast<size_t>(info.width) * bytesPerPixel;
  size_t bytesPerRow = info.bytesPerRow > 0 ? info.bytesPerRow : rowBytes;
  if (bytesPerRow < rowBytes) {
    throw std::invalid_argument("bytesPerRow (" + std::to_string(bytesPerRow) + ") is smaller than width x " +
                                std::to_string(bytesPerPixel) + " bytes.");
  }
  size_t needed = bytesPerRow * (info.height - 1) + rowBytes;
  if (size < needed) {
    throw std::invalid_argument("Pixel buffer has " + std::to_string(size) + " bytes, but " +
                                std::to_string(info.width) + "x" + std::to_string(info.height) + " needs " +
                                std::to_string(needed) + ".");
  }

  Pixels pixels{data, info.width, info.height, bytesPerRow, bytesPerPixel, 0, 1, 2};
  if (info.format == PixelFormat::BGRA) pixels = {data, info.width, info.height, bytesPerRow, 4, 2, 1, 0};

  // Rotation (clockwise, to make the image upright) and mirroring, as an EXIF orientation.
  int orientation;
  switch (info.rotation) {
    case 0: orientation = info.mirror ? 2 : 1; break;
    case 90: orientation = info.mirror ? 5 : 6; break;
    case 180: orientation = info.mirror ? 4 : 3; break;
    case 270: orientation = info.mirror ? 7 : 8; break;
    default:
      throw std::invalid_argument("rotation must be 0, 90, 180 or 270, got " + std::to_string(info.rotation) + ".");
  }
  if (info.cropWidth <= 0 || info.cropHeight <= 0) return process(pixels, orientation, options);

  // Clamp the crop to the upright image, then find the same rectangle in the stored pixels
  // by mapping two opposite corners. The crop is a view into `data`: nothing is copied.
  bool swapsSides = orientation >= 5;
  int uprightW = swapsSides ? info.height : info.width;
  int uprightH = swapsSides ? info.width : info.height;
  int x0 = std::clamp(info.cropX, 0, uprightW - 1);
  int y0 = std::clamp(info.cropY, 0, uprightH - 1);
  int x1 = std::clamp(info.cropX + info.cropWidth, x0 + 1, uprightW);
  int y1 = std::clamp(info.cropY + info.cropHeight, y0 + 1, uprightH);
  int ax, ay, bx, by;
  storedPosition(orientation, x0, y0, info.width, info.height, ax, ay);
  storedPosition(orientation, x1 - 1, y1 - 1, info.width, info.height, bx, by);
  int sx = std::min(ax, bx), sy = std::min(ay, by);
  Pixels cropped = pixels;
  cropped.data = pixels.data + static_cast<size_t>(sy) * bytesPerRow + static_cast<size_t>(sx) * bytesPerPixel;
  cropped.width = std::abs(bx - ax) + 1;
  cropped.height = std::abs(by - ay) + 1;

  Result result = process(cropped, orientation, options);
  result.cropX = x0;
  result.cropY = y0;
  return result;
}

Result fromFile(const std::string& path, const Options& options) {
  if (path.rfind("content://", 0) == 0 || path.rfind("ph://", 0) == 0 || path.rfind("http", 0) == 0) {
    throw std::invalid_argument("Pass a local file path or file:// URI, not " + path.substr(0, path.find(':')) +
                                "://. Copy the image to a local file first.");
  }
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("Could not open image: " + path);
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  if (bytes.empty()) throw std::runtime_error("Image file is empty: " + path);
  return fromEncoded(bytes.data(), bytes.size(), options);
}

} // namespace margelo::nitro::ondeviceai::image
