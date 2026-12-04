#pragma once

#include <cstdint>
#include <string>

namespace margelo::nitro::ondeviceai {

/** Physical RAM, in bytes. */
uint64_t totalMemoryBytes();

/** Memory the app can still use before the OS kills it, in bytes. 0 when unknown. */
uint64_t availableMemoryBytes();

/** Sets iOS's "exclude from backup" flag on a path. Always true on Android, which has no such flag. */
bool excludeFromBackup(const std::string& path);

} // namespace margelo::nitro::ondeviceai
