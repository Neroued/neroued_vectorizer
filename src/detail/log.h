#pragma once

/// \file log.h
/// \brief Private library-scoped spdlog logger (never mutates host default logger).

#include <spdlog/logger.h>

namespace neroued::vectorizer::detail {

spdlog::logger& Logger();

} // namespace neroued::vectorizer::detail
