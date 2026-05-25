#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <strings.h>
#include <vector>

namespace rtp_llm {

inline bool kvCacheDebugLogEnabled() {
    static const bool enabled = []() {
        const char* value = std::getenv("KV_CACHE_DEBUG_LOG");
        if (value == nullptr) {
            return false;
        }
        return strcmp(value, "1") == 0 || strcasecmp(value, "true") == 0 || strcasecmp(value, "on") == 0;
    }();
    return enabled;
}

// -1: use caller default, 0: render all, >0: render that many entries.
inline int64_t kvCacheDebugKeyLimitOverride() {
    static const int64_t limit = []() -> int64_t {
        const char* value = std::getenv("KV_CACHE_DEBUG_KEY_LIMIT");
        if (value == nullptr || value[0] == '\0') {
            return -1;
        }
        if (strcmp(value, "0") == 0 || strcasecmp(value, "all") == 0 || strcasecmp(value, "full") == 0) {
            return 0;
        }
        char*         end    = nullptr;
        const int64_t parsed = std::strtoll(value, &end, 10);
        if (end == value || parsed < 0) {
            return -1;
        }
        return parsed;
    }();
    return limit;
}

template<typename T>
std::string previewVector(const std::vector<T>& values, size_t limit = 8) {
    const int64_t override_limit = kvCacheDebugKeyLimitOverride();
    if (override_limit >= 0) {
        limit = static_cast<size_t>(override_limit);
    }

    const size_t       render_limit = limit == 0 ? values.size() : limit;
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < values.size() && i < render_limit; ++i) {
        if (i != 0) {
            oss << ",";
        }
        oss << values[i];
    }
    if (limit != 0 && values.size() > limit) {
        oss << ",...";
    }
    oss << "]";
    return oss.str();
}

}  // namespace rtp_llm
