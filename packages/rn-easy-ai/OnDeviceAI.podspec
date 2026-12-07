require "json"

package = JSON.parse(File.read(File.join(__dir__, "package.json")))

# Fetch the prebuilt sherpa-onnx + ONNX Runtime xcframeworks (cached after the first run).
unless system("node", File.join(__dir__, "scripts", "download-prebuilt.js"), "ios")
  raise "[OnDeviceAI] Could not download the prebuilt sherpa-onnx / ONNX Runtime binaries."
end

Pod::Spec.new do |s|
  s.name         = "OnDeviceAI"
  s.version      = package["version"]
  s.summary      = package["description"]
  s.homepage     = "https://github.com/ducdinh-codehub/rn-easy-ai"
  s.license      = package["license"]
  s.authors      = package["author"]

  s.platforms    = { :ios => min_ios_version_supported }
  s.source       = { :git => "https://github.com/ducdinh-codehub/rn-easy-ai.git", :tag => "#{s.version}" }

  s.source_files = [
    "ios/**/*.{h,m,mm,swift}",
    "cpp/*.{hpp,cpp}",
  ]

  # One ONNX Runtime, shared by sherpa-onnx and our own ONNX sessions. Both are static.
  s.vendored_frameworks = [
    "prebuilt/ios/onnxruntime.xcframework",
    "prebuilt/ios/sherpa-onnx.xcframework",
  ]
  s.frameworks = ["Foundation", "CoreML", "Accelerate", "AVFoundation", "CoreMedia", "CoreVideo", "UIKit"]

  # The Swift camera view calls the C++ detector through Swift/C++ interop, so its header
  # must be public. It only uses std types; ONNX Runtime headers stay private.
  s.public_header_files = ["cpp/CameraDetector.hpp"]
  s.libraries = ["c++"]

  s.pod_target_xcconfig = {
    "HEADER_SEARCH_PATHS" => "\"$(PODS_TARGET_SRCROOT)/cpp/third_party/include\"",
    "CLANG_CXX_LANGUAGE_STANDARD" => "c++20",
  }

  load "nitrogen/generated/ios/OnDeviceAI+autolinking.rb"
  add_nitrogen_files(s)

  s.dependency "React-jsi"
  s.dependency "React-callinvoker"
  install_modules_dependencies(s)
end
