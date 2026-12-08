project(OnDeviceAI)
cmake_minimum_required(VERSION 3.9.0)

set(PACKAGE_NAME OnDeviceAI)
set(CMAKE_VERBOSE_MAKEFILE ON)
set(CMAKE_CXX_STANDARD 20)

set(PREBUILT_DIR ${CMAKE_SOURCE_DIR}/../prebuilt/android/jniLibs/${ANDROID_ABI})

# One ONNX Runtime, shared by sherpa-onnx and our own ONNX sessions.
add_library(onnxruntime SHARED IMPORTED)
set_target_properties(onnxruntime PROPERTIES IMPORTED_LOCATION ${PREBUILT_DIR}/libonnxruntime.so)
add_library(sherpa-onnx-c-api SHARED IMPORTED)
set_target_properties(sherpa-onnx-c-api PROPERTIES IMPORTED_LOCATION ${PREBUILT_DIR}/libsherpa-onnx-c-api.so)

add_library(${PACKAGE_NAME} SHARED
        src/main/cpp/cpp-adapter.cpp
        ../cpp/OrtShared.cpp
        ../cpp/DeviceInfo.cpp
        ../cpp/HybridOnDeviceAI.cpp
        ../cpp/HybridOnnxSession.cpp
        ../cpp/HybridSpeakerEmbedder.cpp
        ../cpp/HybridOfflineTts.cpp
        ../cpp/HybridSpeechRecognizer.cpp
        ../cpp/HybridVoiceActivityDetector.cpp
        ../cpp/ImageDecoder.cpp
        ../cpp/CameraDetector.cpp
)

# Add Nitrogen specs
include(${CMAKE_SOURCE_DIR}/../nitrogen/generated/android/OnDeviceAI+autolinking.cmake)

include_directories(
        "src/main/cpp"
        "../cpp"
        "../cpp/third_party/include"
)

find_library(LOG_LIB log)

target_link_libraries(
        ${PACKAGE_NAME}
        ${LOG_LIB}
        android
        onnxruntime
        sherpa-onnx-c-api
)
