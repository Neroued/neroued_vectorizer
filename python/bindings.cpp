#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <neroued/vectorizer/error.h>
#include <neroued/vectorizer/logging.h>
#include <neroued/vectorizer/vectorizer.h>

#include <opencv2/core.hpp>

#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <tuple>

namespace py = pybind11;
using namespace neroued::vectorizer;

namespace {

cv::Mat numpy_to_mat(const py::array& arr) {
    const bool u8  = arr.dtype().is(py::dtype::of<uint8_t>());
    const bool u16 = arr.dtype().is(py::dtype::of<uint16_t>());
    if (!u8 && !u16) throw InputError("image array dtype must be uint8 or uint16");
    const auto original = arr.request();
    if (original.ndim != 2 && original.ndim != 3)
        throw InputError("image array shape must be (H,W), (H,W,3), or (H,W,4)");
    const int channels = original.ndim == 2 ? 1 : static_cast<int>(original.shape[2]);
    if (channels != 1 && channels != 3 && channels != 4)
        throw InputError("image must have 1, 3, or 4 channels");
    if (original.shape[0] <= 0 || original.shape[1] <= 0 ||
        original.shape[0] > std::numeric_limits<int>::max() ||
        original.shape[1] > std::numeric_limits<int>::max())
        throw InputError("invalid image dimensions");
    py::array contiguous = u8 ? py::array(py::array_t<uint8_t, py::array::c_style>::ensure(arr))
                              : py::array(py::array_t<uint16_t, py::array::c_style>::ensure(arr));
    if (!contiguous) throw InputError("could not copy image array");
    auto buffer = contiguous.request();
    return cv::Mat(static_cast<int>(buffer.shape[0]), static_cast<int>(buffer.shape[1]),
                   CV_MAKETYPE(u8 ? CV_8U : CV_16U, channels), buffer.ptr)
        .clone();
}

} // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "neroued_vectorizer V3: high-precision raster-to-SVG vectorization engine.";

    InitLogging(spdlog::level::warn);

    // ── Logging ─────────────────────────────────────────────────────────────
    m.def(
        "set_log_level", [](const std::string& level) { InitLogging(ParseLogLevel(level)); },
        py::arg("level"),
        "Set C++ log verbosity: 'trace', 'debug', 'info', 'warn', 'error', 'off'.");

    // ── Enums ───────────────────────────────────────────────────────────────
    py::enum_<TraceMode>(m, "TraceMode")
        .value("Auto", TraceMode::Auto)
        .value("FlatGraphic", TraceMode::FlatGraphic)
        .value("Illustration", TraceMode::Illustration)
        .value("Photo", TraceMode::Photo)
        .value("Grayscale", TraceMode::Grayscale)
        .value("BlackAndWhite", TraceMode::BlackAndWhite)
        .value("LineArt", TraceMode::LineArt);

    py::enum_<TraceMethod>(m, "TraceMethod")
        .value("Auto", TraceMethod::Auto)
        .value("Abutting", TraceMethod::Abutting)
        .value("Overlapping", TraceMethod::Overlapping);

    py::enum_<SeamStrategy>(m, "SeamStrategy")
        .value("None_", SeamStrategy::None)
        .value("ClippedSeamStrokes", SeamStrategy::ClippedSeamStrokes)
        .value("MicroOverlap", SeamStrategy::MicroOverlap);

    py::enum_<PaletteMode>(m, "PaletteMode")
        .value("Auto", PaletteMode::Auto)
        .value("Limited", PaletteMode::Limited)
        .value("FullTone", PaletteMode::FullTone);

    py::enum_<TracePreset>(m, "TracePreset")
        .value("Auto", TracePreset::Auto)
        .value("FlatLogo", TracePreset::FlatLogo)
        .value("Illustration", TracePreset::Illustration)
        .value("HighFidelityPhoto", TracePreset::HighFidelityPhoto)
        .value("LowFidelityPhoto", TracePreset::LowFidelityPhoto)
        .value("Colors3", TracePreset::Colors3)
        .value("Colors6", TracePreset::Colors6)
        .value("Colors16", TracePreset::Colors16)
        .value("ShadesOfGray", TracePreset::ShadesOfGray)
        .value("BlackAndWhiteLogo", TracePreset::BlackAndWhiteLogo)
        .value("TechnicalDrawing", TracePreset::TechnicalDrawing)
        .value("LineArt", TracePreset::LineArt);

    // ── Rgb ──────────────────────────────────────────────────────────────────
    py::class_<Rgb>(m, "Rgb", "Linear sRGB color with components in [0, 1].")
        .def(py::init<>())
        .def(py::init<float, float, float>(), py::arg("r"), py::arg("g"), py::arg("b"))
        .def_property(
            "r", [](const Rgb& self) { return self.r(); }, [](Rgb& self, float v) { self.r() = v; })
        .def_property(
            "g", [](const Rgb& self) { return self.g(); }, [](Rgb& self, float v) { self.g() = v; })
        .def_property(
            "b", [](const Rgb& self) { return self.b(); }, [](Rgb& self, float v) { self.b() = v; })
        .def_static("from_rgb255", &Rgb::FromRgb255, py::arg("r"), py::arg("g"), py::arg("b"))
        .def("to_rgb255",
             [](const Rgb& self) -> std::tuple<int, int, int> {
                 uint8_t r, g, b;
                 self.ToRgb255(r, g, b);
                 return {r, g, b};
             })
        .def(
            "__eq__", [](const Rgb& a, const Rgb& b) { return a.NearlyEqual(b); }, py::arg("other"))
        .def("__repr__", [](const Rgb& self) {
            uint8_t r8, g8, b8;
            self.ToRgb255(r8, g8, b8);
            std::ostringstream os;
            os << "Rgb(r=" << self.r() << ", g=" << self.g() << ", b=" << self.b() << ")  # sRGB("
               << int(r8) << ", " << int(g8) << ", " << int(b8) << ")";
            return os.str();
        });

    // ── VectorizerConfig ─────────────────────────────────────────────────────
    py::class_<VectorizerConfig>(m, "VectorizerConfig")
        .def(py::init<>())
        .def_static("from_preset", &VectorizerConfig::FromPreset, py::arg("preset"))
        .def_static("from_preset_name", &VectorizerConfig::FromPresetName, py::arg("name"))
        .def_readwrite("mode", &VectorizerConfig::mode)
        .def_readwrite("method", &VectorizerConfig::method)
        .def_readwrite("seam_strategy", &VectorizerConfig::seam_strategy)
        .def_readwrite("palette", &VectorizerConfig::palette)
        .def_readwrite("max_colors", &VectorizerConfig::max_colors)
        .def_readwrite("color_detail", &VectorizerConfig::color_detail)
        .def_readwrite("threshold", &VectorizerConfig::threshold)
        .def_readwrite("path_fidelity", &VectorizerConfig::path_fidelity)
        .def_readwrite("corners", &VectorizerConfig::corners)
        .def_readwrite("noise_min_area", &VectorizerConfig::noise_min_area)
        .def_readwrite("detect_gradients", &VectorizerConfig::detect_gradients)
        .def_readwrite("detect_shapes", &VectorizerConfig::detect_shapes)
        .def_readwrite("snap_curves_to_lines", &VectorizerConfig::snap_curves_to_lines)
        .def_readwrite("create_fills", &VectorizerConfig::create_fills)
        .def_readwrite("create_strokes", &VectorizerConfig::create_strokes)
        .def_readwrite("max_stroke_width", &VectorizerConfig::max_stroke_width)
        .def_readwrite("preserve_alpha", &VectorizerConfig::preserve_alpha)
        .def_readwrite("ignore_background", &VectorizerConfig::ignore_background)
        .def_readwrite("auto_grouping", &VectorizerConfig::auto_grouping)
        .def_readwrite("analytic_polish", &VectorizerConfig::analytic_polish)
        .def_readwrite("refine_face_colors", &VectorizerConfig::refine_face_colors)
        .def_readwrite("max_working_dim", &VectorizerConfig::max_working_dim)
        .def_readwrite("max_threads", &VectorizerConfig::max_threads)
        .def_readwrite("compute_quality", &VectorizerConfig::compute_quality)
        .def_readwrite("max_anchors", &VectorizerConfig::max_anchors);

    // ── QualityMetrics ───────────────────────────────────────────────────────
    py::class_<QualityMetrics>(m, "QualityMetrics")
        .def_readonly("computed", &QualityMetrics::computed)
        .def_readonly("mean_delta_e", &QualityMetrics::mean_delta_e)
        .def_readonly("p95_delta_e", &QualityMetrics::p95_delta_e)
        .def_readonly("p99_delta_e", &QualityMetrics::p99_delta_e)
        .def_readonly("max_delta_e", &QualityMetrics::max_delta_e)
        .def_readonly("edge_delta_e", &QualityMetrics::edge_delta_e)
        .def_readonly("max_alpha_error", &QualityMetrics::max_alpha_error)
        .def_readonly("half_scale_mean_delta_e", &QualityMetrics::half_scale_mean_delta_e)
        .def_readonly("half_scale_p95_delta_e", &QualityMetrics::half_scale_p95_delta_e);

    // ── VectorizerResult ─────────────────────────────────────────────────────
    py::class_<VectorizerResult>(m, "VectorizerResult")
        .def_readonly("svg_content", &VectorizerResult::svg_content)
        .def_readonly("width", &VectorizerResult::width)
        .def_readonly("height", &VectorizerResult::height)
        .def_readonly("resolved_mode", &VectorizerResult::resolved_mode)
        .def_readonly("resolved_method", &VectorizerResult::resolved_method)
        .def_readonly("num_shapes", &VectorizerResult::num_shapes)
        .def_readonly("num_strokes", &VectorizerResult::num_strokes)
        .def_readonly("num_anchors", &VectorizerResult::num_anchors)
        .def_readonly("num_regions", &VectorizerResult::num_regions)
        .def_readonly("num_gradients", &VectorizerResult::num_gradients)
        .def_readonly("num_primitives", &VectorizerResult::num_primitives)
        .def_readonly("resolved_num_colors", &VectorizerResult::resolved_num_colors)
        .def_readonly("palette", &VectorizerResult::palette)
        .def_readonly("uses_alpha_mask", &VectorizerResult::uses_alpha_mask)
        .def_readonly("quality", &VectorizerResult::quality)
        .def(
            "save",
            [](const VectorizerResult& self, const std::string& path) {
                py::gil_scoped_release release;
                std::ofstream f(path, std::ios::binary);
                if (!f) throw IOError("Cannot write to: " + path);
                f << self.svg_content;
                f.close();
                if (!f) throw IOError("Failed to write to: " + path);
            },
            py::arg("path"), "Save SVG content to a file.")
        .def("__repr__",
             [](const VectorizerResult& self) {
                 std::ostringstream os;
                 os << "VectorizerResult(width=" << self.width << ", height=" << self.height
                    << ", num_shapes=" << self.num_shapes << ", num_strokes=" << self.num_strokes
                    << ", num_anchors=" << self.num_anchors
                    << ", colors=" << self.resolved_num_colors << ")";
                 return os.str();
             })
        .def("__len__", [](const VectorizerResult& self) { return self.svg_content.size(); });

    // ── Exception translation ────────────────────────────────────────────────
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const InputError& e) {
            PyErr_SetString(PyExc_ValueError, e.what());
        } catch (const IOError& e) {
            PyErr_SetString(PyExc_OSError, e.what());
        } catch (const InternalError& e) {
            PyErr_SetString(PyExc_RuntimeError, e.what());
        } catch (const Error& e) { PyErr_SetString(PyExc_RuntimeError, e.what()); }
    });

    // ── vectorize ────────────────────────────────────────────────────────────
    m.def(
        "vectorize",
        [](py::object input, const VectorizerConfig& config) -> VectorizerResult {
            if (py::isinstance<py::str>(input)) {
                std::string path = input.cast<std::string>();
                py::gil_scoped_release release;
                return Vectorize(path, config);
            }
            if (py::isinstance<py::bytes>(input)) {
                std::string buf = input.cast<std::string>();
                py::gil_scoped_release release;
                return Vectorize(reinterpret_cast<const uint8_t*>(buf.data()), buf.size(), config);
            }
            if (py::isinstance<py::array>(input)) {
                cv::Mat mat = numpy_to_mat(input);
                py::gil_scoped_release release;
                return Vectorize(mat, config);
            }
            throw InputError(
                "input must be str (file path), bytes (encoded image), or numpy.ndarray");
        },
        py::arg("input"), py::arg("config") = VectorizerConfig{},
        "Vectorize a raster image to SVG.");
}
