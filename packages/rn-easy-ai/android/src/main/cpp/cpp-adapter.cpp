#include <fbjni/fbjni.h>
#include <jni.h>

#include "OnDeviceAIOnLoad.hpp"

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void*) {
  return facebook::jni::initialize(vm, []() { margelo::nitro::ondeviceai::registerAllNatives(); });
}
