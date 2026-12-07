# Third-party headers

Copied unchanged from the sherpa-onnx v1.13.4 iOS release, so both platforms compile
against exactly the runtime they link:

- `*.h` (root): ONNX Runtime 1.27.0 C/C++ API. MIT License, Copyright (c) Microsoft Corporation.
- `sherpa-onnx/c-api/c-api.h`: sherpa-onnx C API. Apache License 2.0, Copyright (c) Xiaomi Corporation.

Also vendored:

- `stb/stb_image.h`: [stb_image](https://github.com/nothings/stb) v2.34, used by
  `ImageDecoder.cpp` to decode JPEG, PNG and BMP. MIT License or public domain, Sean Barrett.
  Compiled with `STB_IMAGE_STATIC`, so it can't clash with another library's copy.

The binaries are not committed. `scripts/download-prebuilt.js` fetches them during
`pod install` (iOS) and the Gradle build (Android). When bumping versions, update these
headers and `sherpaOnnxVersion` / `onnxruntimeVersion` in package.json together.
