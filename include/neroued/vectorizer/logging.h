#pragma once

/// \file logging.h
/// \brief Library-scoped logging configuration without exposing third-party logger headers.

#include <string_view>

namespace neroued::vectorizer {

enum class LogLevel {
    Trace,
    Debug,
    Info,
    Warn,
    Error,
    Off,
};

/// Configure verbosity for the internal neroued_vectorizer logger.
void SetLogLevel(LogLevel level);

/// Parse a case-insensitive log level string ("trace", "debug", "info", "warn", "error", "off").
LogLevel ParseLogLevel(std::string_view level);

} // namespace neroued::vectorizer
