#include "DeviceInfo.hpp"

#include <unistd.h>

#if defined(__APPLE__)
#include <CoreFoundation/CoreFoundation.h>
#include <TargetConditionals.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif
#else
#include <fstream>
#include <sstream>
#endif

namespace margelo::nitro::ondeviceai {

uint64_t totalMemoryBytes() {
  long pages = sysconf(_SC_PHYS_PAGES);
  long pageSize = sysconf(_SC_PAGESIZE);
  if (pages <= 0 || pageSize <= 0) return 0;
  return static_cast<uint64_t>(pages) * static_cast<uint64_t>(pageSize);
}

uint64_t availableMemoryBytes() {
#if defined(__APPLE__)
#if TARGET_OS_IPHONE
  // The app's own headroom before jetsam kills it, which is lower than free RAM.
  return static_cast<uint64_t>(os_proc_available_memory());
#else
  return 0;
#endif
#else
  // MemAvailable already counts memory the kernel can reclaim (page cache etc.).
  std::ifstream meminfo("/proc/meminfo");
  std::string line;
  while (std::getline(meminfo, line)) {
    if (line.rfind("MemAvailable:", 0) == 0) {
      std::istringstream fields(line.substr(13));
      uint64_t kb = 0;
      fields >> kb;
      return kb * 1024;
    }
  }
  return 0;
#endif
}

bool excludeFromBackup(const std::string& path) {
#if defined(__APPLE__)
  CFURLRef url = CFURLCreateFromFileSystemRepresentation(
      kCFAllocatorDefault, reinterpret_cast<const UInt8*>(path.c_str()), static_cast<CFIndex>(path.size()), true);
  if (url == nullptr) return false;
  Boolean ok = CFURLSetResourcePropertyForKey(url, kCFURLIsExcludedFromBackupKey, kCFBooleanTrue, nullptr);
  CFRelease(url);
  return ok;
#else
  (void)path;
  return true;
#endif
}

} // namespace margelo::nitro::ondeviceai
