cmake_minimum_required(VERSION 3.16)

# ── Version from git tag ─────────────────────────────────────────────────────
find_package(Git QUIET)
if(GIT_FOUND)
    execute_process(
        COMMAND ${GIT_EXECUTABLE} describe --tags --match "v*" --abbrev=0
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        OUTPUT_VARIABLE GIT_TAG OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
    if(GIT_TAG)
        string(REGEX REPLACE "^v" "" NV_VERSION "${GIT_TAG}")
        string(REGEX REPLACE "[^0-9.].*" "" NV_VERSION "${NV_VERSION}")
    endif()
endif()
if(NOT NV_VERSION)
    set(NV_VERSION "0.0.0")
endif()

project(neroued_vectorizer VERSION ${NV_VERSION} LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(GNUInstallDirs)

# ── Options ──────────────────────────────────────────────────────────────────
option(NV_BUILD_APPS "Build CLI applications" ON)
option(NV_BUILD_TESTS "Build unit tests" ON)
option(NV_BUILD_PYTHON "Build Python bindings (requires pybind11)" OFF)
option(NV_ENABLE_QUALITY_EVAL "Build optional LunaSVG quality evaluation" ON)

# ── Dependencies ─────────────────────────────────────────────────────────────
find_package(Threads REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
if(OpenCV_VERSION VERSION_LESS "4.5")
    message(FATAL_ERROR "OpenCV >= 4.5 is required (found ${OpenCV_VERSION})")
endif()
find_package(ZLIB REQUIRED)

include(FetchContent)

# spdlog
if(NOT TARGET spdlog::spdlog_header_only AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/spdlog/CMakeLists.txt")
    add_subdirectory(3rdparty/spdlog EXCLUDE_FROM_ALL)
elseif(NOT TARGET spdlog::spdlog_header_only)
    find_package(spdlog QUIET)
    if(NOT spdlog_FOUND)
        set(SPDLOG_BUILD_EXAMPLE OFF CACHE BOOL "" FORCE)
        set(SPDLOG_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(SPDLOG_BUILD_BENCH OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(spdlog
            GIT_REPOSITORY https://github.com/gabime/spdlog.git
            GIT_TAG v1.14.1
            GIT_SHALLOW TRUE)
        FetchContent_MakeAvailable(spdlog)
    endif()
endif()

# Optional quality-evaluation renderer (used when compute_quality=true and in tests).
if((NV_ENABLE_QUALITY_EVAL OR NV_BUILD_TESTS) AND NOT TARGET lunasvg::lunasvg)
    set(LUNASVG_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LUNASVG_DISABLE_LOAD_SYSTEM_FONTS ON CACHE BOOL "" FORCE)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/lunasvg/CMakeLists.txt")
        add_subdirectory(3rdparty/lunasvg EXCLUDE_FROM_ALL)
    else()
        FetchContent_Declare(lunasvg
            GIT_REPOSITORY https://github.com/sammycage/lunasvg.git
            GIT_TAG v3.5.0
            GIT_SHALLOW TRUE)
        FetchContent_MakeAvailable(lunasvg)
    endif()
endif()

# ── Main library ─────────────────────────────────────────────────────────────
set(NV_SOURCES
    src/config.cpp
    src/logging.cpp
    src/vectorizer.cpp
    src/pipeline.cpp
    src/detail/icc_utils.cpp
    src/preprocess/deblock.cpp
    src/preprocess/denoise_filter.cpp
    src/preprocess/normalize.cpp
    src/paint/gradient_detect.cpp
    src/paint/quantize.cpp
    src/paint/edge_settle.cpp
    src/paint/face_refine.cpp
    src/paint/soft_unmix.cpp
    src/topology/planar_builder.cpp
    src/topology/subpixel_crack.cpp
    src/topology/junctions.cpp
    src/geometry/primitives.cpp
    src/geometry/dp_bezier.cpp
    src/geometry/analytic_polish.cpp
    src/geometry/centerline.cpp
    src/compose/abutting.cpp
    src/compose/overlapping.cpp
    src/compose/alpha_compose.cpp
    src/output/write_svg.cpp)

if(NV_ENABLE_QUALITY_EVAL)
    list(APPEND NV_SOURCES src/eval/quality.cpp)
endif()

add_library(neroued_vectorizer STATIC ${NV_SOURCES})

add_library(neroued::vectorizer ALIAS neroued_vectorizer)

target_include_directories(neroued_vectorizer
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src)

target_link_libraries(neroued_vectorizer
    PRIVATE
        opencv_core opencv_imgproc opencv_imgcodecs
        spdlog::spdlog_header_only
        Threads::Threads
        ZLIB::ZLIB)

if(NV_ENABLE_QUALITY_EVAL)
    target_compile_definitions(neroued_vectorizer PRIVATE NV_ENABLE_QUALITY_EVAL=1)
    target_link_libraries(neroued_vectorizer PRIVATE lunasvg::lunasvg)
endif()

# Optional: lcms2 + libjpeg for ICC color management
find_library(LCMS2_LIBRARY lcms2)
find_path(LCMS2_INCLUDE_DIR lcms2.h)
if(LCMS2_LIBRARY AND LCMS2_INCLUDE_DIR)
    find_package(JPEG QUIET)
    if(JPEG_FOUND)
        target_include_directories(neroued_vectorizer PRIVATE ${LCMS2_INCLUDE_DIR})
        target_link_libraries(neroued_vectorizer PRIVATE ${LCMS2_LIBRARY} JPEG::JPEG)
        target_compile_definitions(neroued_vectorizer PRIVATE NV_HAS_LCMS2=1)
        message(STATUS "Found lcms2: ${LCMS2_LIBRARY}")
    endif()
endif()

# Compiler flags
target_compile_options(neroued_vectorizer PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/W3>
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra>
    $<$<AND:$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Release>>:/O2>
    $<$<AND:$<NOT:$<CXX_COMPILER_ID:MSVC>>,$<CONFIG:Release>>:-O3>
    $<$<AND:$<NOT:$<CXX_COMPILER_ID:MSVC>>,$<CONFIG:RelWithDebInfo>>:-O2 -g>)

# ── CLI apps ─────────────────────────────────────────────────────────────────
if(NV_BUILD_APPS)
    add_subdirectory(apps)
endif()

# ── Tests ────────────────────────────────────────────────────────────────────
if(NV_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# ── Python bindings ───────────────────────────────────────────────────────────
if(NV_BUILD_PYTHON)
    set(PYBIND11_FINDPYTHON ON)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_core python/bindings.cpp)
    target_link_libraries(_core PRIVATE neroued_vectorizer)
    target_link_options(_core PRIVATE
        $<$<PLATFORM_ID:Linux>:-Wl,--exclude-libs,ALL>)
    install(TARGETS _core DESTINATION neroued_vectorizer)
endif()

# ── Install ──────────────────────────────────────────────────────────────────
install(TARGETS neroued_vectorizer
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(DIRECTORY include/neroued
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING PATTERN "*.h")
