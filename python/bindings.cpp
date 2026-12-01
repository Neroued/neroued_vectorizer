#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <neroued/vectorizer/error.h>
#include <neroued/vectorizer/logging.h>
#include <neroued/vectorizer/vectorizer.h>

#include <cctype>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace py = pybind11;
using namespace neroued::vectorizer;

namespace {

std::string NormalizeKey(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    for (unsigned char ch : input) {
        if (ch == '_' || ch == '-' || std::isspace(ch)) continue;
        out.push_back(static_cast<char>(std::tolower(ch)));
    }
    return out;
}

std::filesystem::path Utf8ToPath(const std::string& utf8) {
    std::u8string u8(reinterpret_cast<const char8_t*>(utf8.data()), utf8.size());
    return std::filesystem::path(u8);
}

std::string ToSnakeCase(TraceMode mode) {
    switch (mode) {
    case TraceMode::Auto:
        return "auto";
    case TraceMode::FlatGraphic:
        return "flat_graphic";
    case TraceMode::Illustration:
        return "illustration";
    case TraceMode::Photo:
        return "photo";
    case TraceMode::Grayscale:
        return "grayscale";
    case TraceMode::BlackAndWhite:
        return "black_and_white";
    case TraceMode::LineArt:
        return "line_art";
    }
    return "auto";
}

std::string ToSnakeCase(TraceMethod method) {
    switch (method) {
    case TraceMethod::Auto:
        return "auto";
    case TraceMethod::Abutting:
        return "abutting";
    case TraceMethod::Overlapping:
        return "overlapping";
    }
    return "auto";
}

std::string ToSnakeCase(SeamStrategy strategy) {
    switch (strategy) {
    case SeamStrategy::None:
        return "none";
    case SeamStrategy::ClippedSeamStrokes:
        return "clipped_seam_strokes";
    case SeamStrategy::MicroOverlap:
        return "micro_overlap";
    }
    return "clipped_seam_strokes";
}

std::string ToSnakeCase(PaletteMode palette) {
    switch (palette) {
    case PaletteMode::Auto:
        return "auto";
    case PaletteMode::Limited:
        return "limited";
    case PaletteMode::FullTone:
        return "full_tone";
    }
    return "auto";
}

TraceMode CoerceTraceMode(const py::handle& value) {
    if (py::isinstance<TraceMode>(value)) return value.cast<TraceMode>();
    if (py::isinstance<py::str>(value)) {
        const std::string key = NormalizeKey(value.cast<std::string>());
        if (key == "auto") return TraceMode::Auto;
        if (key == "flatgraphic") return TraceMode::FlatGraphic;
        if (key == "illustration") return TraceMode::Illustration;
        if (key == "photo") return TraceMode::Photo;
        if (key == "grayscale" || key == "greyscale") return TraceMode::Grayscale;
        if (key == "blackandwhite" || key == "bw") return TraceMode::BlackAndWhite;
        if (key == "lineart") return TraceMode::LineArt;
        throw InputError("Unknown TraceMode: '" + value.cast<std::string>() + "'");
    }
    throw InputError("mode must be a TraceMode enum or string");
}

TraceMethod CoerceTraceMethod(const py::handle& value) {
    if (py::isinstance<TraceMethod>(value)) return value.cast<TraceMethod>();
    if (py::isinstance<py::str>(value)) {
        const std::string key = NormalizeKey(value.cast<std::string>());
        if (key == "auto") return TraceMethod::Auto;
        if (key == "abutting") return TraceMethod::Abutting;
        if (key == "overlapping") return TraceMethod::Overlapping;
        throw InputError("Unknown TraceMethod: '" + value.cast<std::string>() + "'");
    }
    throw InputError("method must be a TraceMethod enum or string");
}

SeamStrategy CoerceSeamStrategy(const py::handle& value) {
    if (py::isinstance<SeamStrategy>(value)) return value.cast<SeamStrategy>();
    if (py::isinstance<py::str>(value)) {
        const std::string key = NormalizeKey(value.cast<std::string>());
        if (key == "none") return SeamStrategy::None;
        if (key == "clippedseamstrokes") return SeamStrategy::ClippedSeamStrokes;
        if (key == "microoverlap") return SeamStrategy::MicroOverlap;
        throw InputError("Unknown SeamStrategy: '" + value.cast<std::string>() + "'");
    }
    throw InputError("seam_strategy must be a SeamStrategy enum or string");
}

PaletteMode CoercePaletteMode(const py::handle& value) {
    if (py::isinstance<PaletteMode>(value)) return value.cast<PaletteMode>();
    if (py::isinstance<py::str>(value)) {
        const std::string key = NormalizeKey(value.cast<std::string>());
        if (key == "auto") return PaletteMode::Auto;
        if (key == "limited") return PaletteMode::Limited;
        if (key == "fulltone") return PaletteMode::FullTone;
        throw InputError("Unknown PaletteMode: '" + value.cast<std::string>() + "'");
    }
    throw InputError("palette must be a PaletteMode enum or string");
}

bool CoerceBool(const py::handle& value, std::string_view name) {
    if (!py::isinstance<py::bool_>(value))
        throw InputError("Option '" + std::string(name) + "' must be a bool");
    return value.cast<bool>();
}

int CoerceInt(const py::handle& value, std::string_view name) {
    if (py::isinstance<py::bool_>(value) || !py::isinstance<py::int_>(value))
        throw InputError("Option '" + std::string(name) + "' must be an int");
    return value.cast<int>();
}

double CoerceFloat(const py::handle& value, std::string_view name) {
    if (py::isinstance<py::bool_>(value) ||
        (!py::isinstance<py::float_>(value) && !py::isinstance<py::int_>(value)))
        throw InputError("Option '" + std::string(name) + "' must be a number");
    return value.cast<double>();
}

void ApplyConfigMapping(VectorizerConfig& cfg, const py::dict& mapping) {
    for (auto item : mapping) {
        if (!py::isinstance<py::str>(item.first))
            throw InputError("VectorizerConfig keys must be strings");
        const std::string key = item.first.cast<std::string>();
        const py::handle val  = item.second;

        if (key == "mode")
            cfg.mode = CoerceTraceMode(val);
        else if (key == "method")
            cfg.method = CoerceTraceMethod(val);
        else if (key == "seam_strategy")
            cfg.seam_strategy = CoerceSeamStrategy(val);
        else if (key == "palette")
            cfg.palette = CoercePaletteMode(val);
        else if (key == "max_colors")
            cfg.max_colors = CoerceInt(val, key);
        else if (key == "color_detail")
            cfg.color_detail = CoerceFloat(val, key);
        else if (key == "threshold")
            cfg.threshold = CoerceInt(val, key);
        else if (key == "path_fidelity")
            cfg.path_fidelity = CoerceFloat(val, key);
        else if (key == "corners")
            cfg.corners = CoerceFloat(val, key);
        else if (key == "noise_min_area")
            cfg.noise_min_area = CoerceInt(val, key);
        else if (key == "detect_gradients")
            cfg.detect_gradients = CoerceBool(val, key);
        else if (key == "detect_shapes")
            cfg.detect_shapes = CoerceBool(val, key);
        else if (key == "snap_curves_to_lines")
            cfg.snap_curves_to_lines = CoerceBool(val, key);
        else if (key == "create_fills")
            cfg.create_fills = CoerceBool(val, key);
        else if (key == "create_strokes")
            cfg.create_strokes = CoerceBool(val, key);
        else if (key == "max_stroke_width")
            cfg.max_stroke_width = CoerceFloat(val, key);
        else if (key == "preserve_alpha")
            cfg.preserve_alpha = CoerceBool(val, key);
        else if (key == "ignore_background")
            cfg.ignore_background = CoerceBool(val, key);
        else if (key == "auto_grouping")
            cfg.auto_grouping = CoerceBool(val, key);
        else if (key == "analytic_polish")
            cfg.analytic_polish = CoerceBool(val, key);
        else if (key == "refine_face_colors")
            cfg.refine_face_colors = CoerceBool(val, key);
        else if (key == "max_working_dim")
            cfg.max_working_dim = CoerceInt(val, key);
        else if (key == "max_threads")
            cfg.max_threads = CoerceInt(val, key);
        else if (key == "compute_quality")
            cfg.compute_quality = CoerceBool(val, key);
        else if (key == "max_anchors")
            cfg.max_anchors = CoerceInt(val, key);
        else
            throw InputError("Unknown VectorizerConfig option: '" + key + "'");
    }
}

py::dict ConfigToDict(const VectorizerConfig& cfg) {
    py::dict d;
    d["mode"]                 = ToSnakeCase(cfg.mode);
    d["method"]               = ToSnakeCase(cfg.method);
    d["seam_strategy"]        = ToSnakeCase(cfg.seam_strategy);
    d["palette"]              = ToSnakeCase(cfg.palette);
    d["max_colors"]           = cfg.max_colors;
    d["color_detail"]         = cfg.color_detail;
    d["threshold"]            = cfg.threshold;
    d["path_fidelity"]        = cfg.path_fidelity;
    d["corners"]              = cfg.corners;
    d["noise_min_area"]       = cfg.noise_min_area;
    d["detect_gradients"]     = cfg.detect_gradients;
    d["detect_shapes"]        = cfg.detect_shapes;
    d["snap_curves_to_lines"] = cfg.snap_curves_to_lines;
    d["create_fills"]         = cfg.create_fills;
    d["create_strokes"]       = cfg.create_strokes;
    d["max_stroke_width"]     = cfg.max_stroke_width;
    d["preserve_alpha"]       = cfg.preserve_alpha;
    d["ignore_background"]    = cfg.ignore_background;
    d["auto_grouping"]        = cfg.auto_grouping;
    d["analytic_polish"]      = cfg.analytic_polish;
    d["refine_face_colors"]   = cfg.refine_face_colors;
    d["max_working_dim"]      = cfg.max_working_dim;
    d["max_threads"]          = cfg.max_threads;
    d["compute_quality"]      = cfg.compute_quality;
    d["max_anchors"]          = cfg.max_anchors;
    return d;
}

py::dict QualityToDict(const QualityMetrics& q) {
    py::dict d;
    d["computed"]                = q.computed;
    d["mean_delta_e"]            = q.mean_delta_e;
    d["p95_delta_e"]             = q.p95_delta_e;
    d["p99_delta_e"]             = q.p99_delta_e;
    d["max_delta_e"]             = q.max_delta_e;
    d["edge_delta_e"]            = q.edge_delta_e;
    d["max_alpha_error"]         = q.max_alpha_error;
    d["half_scale_mean_delta_e"] = q.half_scale_mean_delta_e;
    d["half_scale_p95_delta_e"]  = q.half_scale_p95_delta_e;
    return d;
}

std::vector<std::string> ListPresetNames() {
    return {
        "auto",
        "flat_logo",
        "illustration",
        "high_fidelity_photo",
        "low_fidelity_photo",
        "3_colors",
        "6_colors",
        "16_colors",
        "shades_of_gray",
        "bw_logo",
        "technical_drawing",
        "line_art",
    };
}

PixelFormat ResolvePixelFormat(bool is_u8, int channels, const std::string& color_order) {
    const std::string order = NormalizeKey(color_order);
    bool is_rgb             = false;
    if (order == "rgb") {
        is_rgb = true;
    } else if (order == "bgr") {
        is_rgb = false;
    } else {
        throw InputError("color_order must be 'rgb' or 'bgr', got '" + color_order + "'");
    }

    if (is_u8) {
        if (channels == 1) return PixelFormat::Gray8;
        if (channels == 3) return is_rgb ? PixelFormat::Rgb8 : PixelFormat::Bgr8;
        if (channels == 4) return is_rgb ? PixelFormat::Rgba8 : PixelFormat::Bgra8;
    } else {
        if (channels == 1) return PixelFormat::Gray16;
        if (channels == 3) return is_rgb ? PixelFormat::Rgb16 : PixelFormat::Bgr16;
        if (channels == 4) return is_rgb ? PixelFormat::Rgba16 : PixelFormat::Bgra16;
    }
    throw InputError("image must have 1, 3, or 4 channels");
}

VectorizerResult VectorizeNumpyArray(const py::array& arr, const VectorizerConfig& config,
                                     const std::string& color_order) {
    const bool u8  = arr.dtype().is(py::dtype::of<uint8_t>());
    const bool u16 = arr.dtype().is(py::dtype::of<uint16_t>());
    if (!u8 && !u16) throw InputError("image array dtype must be uint8 or uint16");

    const py::buffer_info orig = arr.request();
    if (orig.ndim != 2 && orig.ndim != 3)
        throw InputError("image array shape must be (H, W), (H, W, 1), (H, W, 3), or (H, W, 4)");
    const int channels = orig.ndim == 2 ? 1 : static_cast<int>(orig.shape[2]);
    if (channels != 1 && channels != 3 && channels != 4)
        throw InputError("image array must have 1, 3, or 4 channels");
    if (orig.shape[0] <= 0 || orig.shape[1] <= 0 ||
        orig.shape[0] > std::numeric_limits<int>::max() ||
        orig.shape[1] > std::numeric_limits<int>::max()) {
        throw InputError("invalid image dimensions");
    }

    const PixelFormat fmt           = ResolvePixelFormat(u8, channels, color_order);
    const py::ssize_t elem          = u8 ? 1 : 2;
    const py::ssize_t min_row_bytes = orig.shape[1] * static_cast<py::ssize_t>(channels) * elem;

    const bool row_packed = orig.strides[0] >= min_row_bytes &&
                            ((orig.ndim == 2 && orig.strides[1] == elem) ||
                             (orig.ndim == 3 && orig.strides[2] == elem &&
                              orig.strides[1] == static_cast<py::ssize_t>(channels) * elem));

    if (row_packed) {
        const ImageView view{orig.ptr, static_cast<int>(orig.shape[1]),
                             static_cast<int>(orig.shape[0]), static_cast<size_t>(orig.strides[0]),
                             fmt};
        py::gil_scoped_release release;
        return Vectorize(view, config);
    }

    py::array contiguous = u8 ? py::array(py::array_t<uint8_t, py::array::c_style>::ensure(arr))
                              : py::array(py::array_t<uint16_t, py::array::c_style>::ensure(arr));
    if (!contiguous) throw InputError("could not convert image array to contiguous layout");
    const py::buffer_info buf = contiguous.request();
    const ImageView view{buf.ptr, static_cast<int>(buf.shape[1]), static_cast<int>(buf.shape[0]),
                         static_cast<size_t>(buf.strides[0]), fmt};
    py::gil_scoped_release release;
    return Vectorize(view, config);
}

std::string FsPathToUtf8(const py::object& path_obj) {
    if (py::isinstance<py::str>(path_obj)) return path_obj.cast<std::string>();
    py::object fspath = py::module_::import("os").attr("fspath")(path_obj);
    if (py::isinstance<py::str>(fspath)) return fspath.cast<std::string>();
    if (py::isinstance<py::bytes>(fspath)) {
        return py::module_::import("os").attr("fsdecode")(fspath).cast<std::string>();
    }
    throw InputError("path must be a str or os.PathLike");
}

} // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "neroued_vectorizer: high-precision raster-to-SVG vectorization engine.";

    SetLogLevel(LogLevel::Warn);

    // ── Logging ─────────────────────────────────────────────────────────────
    py::enum_<LogLevel>(m, "LogLevel")
        .value("Trace", LogLevel::Trace)
        .value("Debug", LogLevel::Debug)
        .value("Info", LogLevel::Info)
        .value("Warn", LogLevel::Warn)
        .value("Error", LogLevel::Error)
        .value("Off", LogLevel::Off);

    m.def(
        "set_log_level",
        [](const py::object& level) {
            if (py::isinstance<LogLevel>(level)) {
                SetLogLevel(level.cast<LogLevel>());
            } else if (py::isinstance<py::str>(level)) {
                SetLogLevel(ParseLogLevel(level.cast<std::string>()));
            } else {
                throw InputError("level must be a LogLevel enum or string");
            }
        },
        py::arg("level"),
        "Set C++ log verbosity: LogLevel enum or 'trace', 'debug', 'info', 'warn', 'error', "
        "'off'.");

    m.def("list_presets", &ListPresetNames,
          "Return the canonical list of built-in vectorization preset names.");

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
    py::class_<Rgb>(m, "Rgb", "8-bit sRGB color matching SVG hex notation (#rrggbb).")
        .def(py::init<uint8_t, uint8_t, uint8_t>(), py::arg("r") = 0, py::arg("g") = 0,
             py::arg("b") = 0)
        .def_readwrite("r", &Rgb::r)
        .def_readwrite("g", &Rgb::g)
        .def_readwrite("b", &Rgb::b)
        .def_property_readonly("hex", &Rgb::ToHex, "CSS/SVG hex string '#rrggbb'.")
        .def("to_tuple",
             [](const Rgb& self) -> std::tuple<int, int, int> { return {self.r, self.g, self.b}; })
        .def(
            "__eq__",
            [](const Rgb& a, const py::object& other) -> py::object {
                if (!py::isinstance<Rgb>(other))
                    return py::reinterpret_borrow<py::object>(Py_NotImplemented);
                return py::bool_(a == other.cast<Rgb>());
            },
            py::arg("other"))
        .def("__repr__", [](const Rgb& self) {
            std::ostringstream os;
            os << "Rgb(r=" << int(self.r) << ", g=" << int(self.g) << ", b=" << int(self.b)
               << ", hex='" << self.ToHex() << "')";
            return os.str();
        });

    // ── VectorizerConfig ─────────────────────────────────────────────────────
    py::class_<VectorizerConfig>(m, "VectorizerConfig")
        .def(py::init([](const py::kwargs& kwargs) {
            VectorizerConfig cfg;
            if (kwargs) ApplyConfigMapping(cfg, kwargs);
            return cfg;
        }))
        .def_static(
            "from_preset",
            [](const py::object& preset) -> VectorizerConfig {
                if (py::isinstance<TracePreset>(preset))
                    return VectorizerConfig::FromPreset(preset.cast<TracePreset>());
                if (py::isinstance<py::str>(preset))
                    return VectorizerConfig::FromPresetName(preset.cast<std::string>());
                throw InputError("preset must be a TracePreset enum or string");
            },
            py::arg("preset"), "Create a configuration from a TracePreset enum or preset name.")
        .def_static("from_preset_name", &VectorizerConfig::FromPresetName, py::arg("name"))
        .def_static(
            "from_dict",
            [](const py::object& data, const py::object& base) -> VectorizerConfig {
                py::dict mapping;
                if (py::isinstance<py::dict>(data)) {
                    mapping = data.cast<py::dict>();
                } else {
                    try {
                        mapping = py::dict(data);
                    } catch (const py::error_already_set&) {
                        throw InputError("data must be a mapping");
                    }
                }
                VectorizerConfig cfg;
                if (!base.is_none()) {
                    if (py::isinstance<VectorizerConfig>(base)) {
                        cfg = base.cast<VectorizerConfig>();
                    } else if (py::isinstance<TracePreset>(base)) {
                        cfg = VectorizerConfig::FromPreset(base.cast<TracePreset>());
                    } else if (py::isinstance<py::str>(base)) {
                        cfg = VectorizerConfig::FromPresetName(base.cast<std::string>());
                    } else {
                        throw InputError(
                            "base must be None, VectorizerConfig, TracePreset, or preset name");
                    }
                }
                ApplyConfigMapping(cfg, mapping);
                return cfg;
            },
            py::arg("data"), py::kw_only(), py::arg("base") = py::none(),
            "Construct a configuration from a JSON-compatible mapping.")
        .def("to_dict", &ConfigToDict, "Serialize all configuration fields to a plain dict.")
        .def(
            "copy",
            [](const VectorizerConfig& self, const py::kwargs& overrides) {
                VectorizerConfig out = self;
                if (overrides) ApplyConfigMapping(out, overrides);
                return out;
            },
            "Return a copy of this configuration with optional keyword overrides.")
        .def_property(
            "mode", [](const VectorizerConfig& self) { return self.mode; },
            [](VectorizerConfig& self, const py::object& v) { self.mode = CoerceTraceMode(v); })
        .def_property(
            "method", [](const VectorizerConfig& self) { return self.method; },
            [](VectorizerConfig& self, const py::object& v) { self.method = CoerceTraceMethod(v); })
        .def_property(
            "seam_strategy", [](const VectorizerConfig& self) { return self.seam_strategy; },
            [](VectorizerConfig& self, const py::object& v) {
                self.seam_strategy = CoerceSeamStrategy(v);
            })
        .def_property(
            "palette", [](const VectorizerConfig& self) { return self.palette; },
            [](VectorizerConfig& self, const py::object& v) {
                self.palette = CoercePaletteMode(v);
            })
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
        .def_readwrite("max_anchors", &VectorizerConfig::max_anchors)
        .def(
            "__eq__",
            [](const VectorizerConfig& a, const py::object& other) -> py::object {
                if (!py::isinstance<VectorizerConfig>(other))
                    return py::reinterpret_borrow<py::object>(Py_NotImplemented);
                return py::bool_(a == other.cast<VectorizerConfig>());
            },
            py::arg("other"))
        .def("__repr__", [](const VectorizerConfig& self) {
            std::ostringstream os;
            os << "VectorizerConfig(mode='" << ToSnakeCase(self.mode) << "', method='"
               << ToSnakeCase(self.method) << "', palette='" << ToSnakeCase(self.palette)
               << "', max_colors=" << self.max_colors << ", path_fidelity=" << self.path_fidelity
               << ", max_working_dim=" << self.max_working_dim << ")";
            return os.str();
        });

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
        .def_readonly("half_scale_p95_delta_e", &QualityMetrics::half_scale_p95_delta_e)
        .def("to_dict", &QualityToDict, "Convert metrics to a JSON-serializable dict.")
        .def("__repr__", [](const QualityMetrics& q) {
            std::ostringstream os;
            if (!q.computed) return std::string("QualityMetrics(computed=False)");
            os << std::fixed << std::setprecision(2)
               << "QualityMetrics(mean_delta_e=" << q.mean_delta_e
               << ", p95_delta_e=" << q.p95_delta_e << ", edge_delta_e=" << q.edge_delta_e << ")";
            return os.str();
        });

    // ── VectorizerResult ─────────────────────────────────────────────────────
    py::class_<VectorizerResult>(m, "VectorizerResult")
        .def_readonly("svg", &VectorizerResult::svg)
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
        .def_property_readonly(
            "palette_hex",
            [](const VectorizerResult& self) {
                std::vector<std::string> hexes;
                hexes.reserve(self.palette.size());
                for (const Rgb& c : self.palette) hexes.push_back(c.ToHex());
                return hexes;
            },
            "Distinct palette colors formatted as '#rrggbb' hex strings.")
        .def_readonly("uses_alpha_mask", &VectorizerResult::uses_alpha_mask)
        .def_readonly("elapsed_ms", &VectorizerResult::elapsed_ms)
        .def_readonly("quality", &VectorizerResult::quality)
        .def(
            "to_bytes", [](const VectorizerResult& self) { return py::bytes(self.svg); },
            "Return the UTF-8 encoded SVG document as bytes.")
        .def(
            "to_dict",
            [](const VectorizerResult& self) {
                py::dict d;
                d["width"]               = self.width;
                d["height"]              = self.height;
                d["resolved_mode"]       = ToSnakeCase(self.resolved_mode);
                d["resolved_method"]     = ToSnakeCase(self.resolved_method);
                d["num_shapes"]          = self.num_shapes;
                d["num_strokes"]         = self.num_strokes;
                d["num_anchors"]         = self.num_anchors;
                d["num_regions"]         = self.num_regions;
                d["num_gradients"]       = self.num_gradients;
                d["num_primitives"]      = self.num_primitives;
                d["resolved_num_colors"] = self.resolved_num_colors;
                std::vector<std::string> hexes;
                hexes.reserve(self.palette.size());
                for (const Rgb& c : self.palette) hexes.push_back(c.ToHex());
                d["palette"]         = hexes;
                d["uses_alpha_mask"] = self.uses_alpha_mask;
                d["elapsed_ms"]      = self.elapsed_ms;
                d["svg_bytes"]       = self.svg.size();
                if (self.quality.computed) {
                    d["quality"] = QualityToDict(self.quality);
                } else {
                    d["quality"] = py::none();
                }
                return d;
            },
            "Return a JSON-serializable summary dictionary (excluding raw SVG text).")
        .def(
            "save",
            [](const VectorizerResult& self, const py::object& path_obj) {
                const std::string utf8 = FsPathToUtf8(path_obj);
                const auto fs_path     = Utf8ToPath(utf8);
                py::gil_scoped_release release;
                std::ofstream f(fs_path, std::ios::binary);
                if (!f) throw IOError("Cannot write to: " + utf8);
                f.write(self.svg.data(), static_cast<std::streamsize>(self.svg.size()));
                f.close();
                if (!f) throw IOError("Failed to write to: " + utf8);
            },
            py::arg("path"), "Save the SVG document to a file (accepts str or os.PathLike).")
        .def("__str__", [](const VectorizerResult& self) { return self.svg; })
        .def("__len__", [](const VectorizerResult& self) { return self.svg.size(); })
        .def("__repr__", [](const VectorizerResult& self) {
            std::ostringstream os;
            os << std::fixed << std::setprecision(1) << "VectorizerResult(width=" << self.width
               << ", height=" << self.height << ", mode='" << ToSnakeCase(self.resolved_mode)
               << "', shapes=" << self.num_shapes << ", strokes=" << self.num_strokes
               << ", anchors=" << self.num_anchors << ", colors=" << self.resolved_num_colors
               << ", elapsed_ms=" << self.elapsed_ms << ")";
            return os.str();
        });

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
        [](const py::object& input, const VectorizerConfig& config,
           const std::string& color_order) -> VectorizerResult {
            if (py::isinstance<py::str>(input)) {
                const auto fs_path = Utf8ToPath(input.cast<std::string>());
                py::gil_scoped_release release;
                return Vectorize(fs_path, config);
            }
            if (py::isinstance<py::array>(input)) {
                return VectorizeNumpyArray(input.cast<py::array>(), config, color_order);
            }
            if (py::isinstance<py::bytes>(input)) {
                char* ptr        = nullptr;
                py::ssize_t size = 0;
                if (PYBIND11_BYTES_AS_STRING_AND_SIZE(input.ptr(), &ptr, &size) != 0)
                    throw py::error_already_set();
                const std::span<const uint8_t> span(reinterpret_cast<const uint8_t*>(ptr),
                                                    static_cast<size_t>(size));
                py::gil_scoped_release release;
                return Vectorize(span, config);
            }
            if (py::isinstance<py::buffer>(input)) {
                const py::buffer_info info = py::buffer(input).request();
                if (info.ndim != 1 || info.itemsize != 1) {
                    throw InputError(
                        "encoded image buffer must be a 1D byte buffer (bytes, bytearray, or "
                        "memoryview)");
                }
                std::vector<uint8_t> copy;
                copy.resize(static_cast<size_t>(info.shape[0]));
                const auto* src = static_cast<const uint8_t*>(info.ptr);
                if (info.strides[0] == 1) {
                    if (!copy.empty()) std::memcpy(copy.data(), src, copy.size());
                } else {
                    for (py::ssize_t i = 0; i < info.shape[0]; ++i) {
                        copy[static_cast<size_t>(i)] = src[i * info.strides[0]];
                    }
                }
                py::gil_scoped_release release;
                return Vectorize(std::span<const uint8_t>(copy), config);
            }
            throw InputError(
                "input must be str, os.PathLike, bytes/bytearray/memoryview, PIL.Image, or "
                "numpy.ndarray");
        },
        py::arg("input"), py::arg("config") = VectorizerConfig{}, py::arg("color_order") = "rgb",
        "Low-level vectorization entry point (use neroued_vectorizer.vectorize for Path/PIL/"
        "preset support).");
}
