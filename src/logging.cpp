#include "detail/log.h"

#include <neroued/vectorizer/error.h>
#include <neroued/vectorizer/logging.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <memory>
#include <string>

namespace neroued::vectorizer {
namespace {

spdlog::level::level_enum ToSpdlogLevel(LogLevel level) {
    switch (level) {
    case LogLevel::Trace:
        return spdlog::level::trace;
    case LogLevel::Debug:
        return spdlog::level::debug;
    case LogLevel::Info:
        return spdlog::level::info;
    case LogLevel::Warn:
        return spdlog::level::warn;
    case LogLevel::Error:
        return spdlog::level::err;
    case LogLevel::Off:
        return spdlog::level::off;
    }
    return spdlog::level::warn;
}

std::shared_ptr<spdlog::logger>& PrivateLogger() {
    static std::shared_ptr<spdlog::logger> instance = [] {
        auto sink   = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
        auto logger = std::make_shared<spdlog::logger>("neroued_vectorizer", sink);
        logger->set_level(spdlog::level::warn);
        logger->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%^%l%$] %v");
        logger->flush_on(spdlog::level::warn);
        return logger;
    }();
    return instance;
}

} // namespace

namespace detail {

spdlog::logger& Logger() { return *PrivateLogger(); }

} // namespace detail

void SetLogLevel(LogLevel level) { PrivateLogger()->set_level(ToSpdlogLevel(level)); }

LogLevel ParseLogLevel(std::string_view level) {
    std::string s;
    s.reserve(level.size());
    for (unsigned char ch : level) s.push_back(static_cast<char>(std::tolower(ch)));
    if (s == "trace") return LogLevel::Trace;
    if (s == "debug") return LogLevel::Debug;
    if (s == "info") return LogLevel::Info;
    if (s == "warn" || s == "warning") return LogLevel::Warn;
    if (s == "error" || s == "err") return LogLevel::Error;
    if (s == "off" || s == "none") return LogLevel::Off;
    throw InputError("Unknown log level: '" + std::string(level) +
                     "'. Expected trace, debug, info, warn, error, or off.");
}

} // namespace neroued::vectorizer
