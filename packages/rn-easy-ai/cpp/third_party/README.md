# Third-party headers

Copied unchanged from the sherpa-onnx v1.13.4 iOS release, so both platforms compile
against exactly the runtime they link:

- `*.h` (root): ONNX Runtime 1.27.0 C/C++ API. MIT License, Copyright (c) Microsoft Corporation.
- `sherpa-onnx/c-api/c-api.h`: sherpa-onnx C API. Apache License 2.0, Copyright (c) Xiaomi Corporation.

The binaries are not committed. `scripts/download-prebuilt.js` fetches them during
`pod install` (iOS) and the Gradle build (Android). When bumping versions, update these
headers and `sherpaOnnxVersion` / `onnxruntimeVersion` in package.json together.
