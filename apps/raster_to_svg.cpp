#include <neroued/vectorizer/logging.h>
#include <neroued/vectorizer/vectorizer.h>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

using namespace neroued::vectorizer;

namespace {

std::string NormalizeKey(const std::string& s) {
    std::string out;
    for (unsigned char ch : s)
        if (std::isalnum(ch)) out.push_back(static_cast<char>(std::tolower(ch)));
    return out;
}

TraceMode ParseMode(const std::string& v) {
    const std::string k = NormalizeKey(v);
    if (k == "auto") return TraceMode::Auto;
    if (k == "flat" || k == "flatgraphic" || k == "logo") return TraceMode::FlatGraphic;
    if (k == "illustration" || k == "color") return TraceMode::Illustration;
    if (k == "photo") return TraceMode::Photo;
    if (k == "grayscale" || k == "gray") return TraceMode::Grayscale;
    if (k == "bw" || k == "blackandwhite") return TraceMode::BlackAndWhite;
    if (k == "lineart" || k == "strokes") return TraceMode::LineArt;
    throw std::runtime_error("unknown mode: " + v);
}

TraceMethod ParseMethod(const std::string& v) {
    const std::string k = NormalizeKey(v);
    if (k == "auto") return TraceMethod::Auto;
    if (k == "abutting" || k == "watertight") return TraceMethod::Abutting;
    if (k == "overlapping" || k == "stacked" || k == "layered") return TraceMethod::Overlapping;
    throw std::runtime_error("unknown method: " + v);
}

SeamStrategy ParseSeam(const std::string& v) {
    const std::string k = NormalizeKey(v);
    if (k == "none" || k == "exact") return SeamStrategy::None;
    if (k == "strokes" || k == "clippedseamstrokes" || k == "seamstrokes")
        return SeamStrategy::ClippedSeamStrokes;
    if (k == "overlap" || k == "microoverlap") return SeamStrategy::MicroOverlap;
    throw std::runtime_error("unknown seam strategy: " + v);
}

PaletteMode ParsePalette(const std::string& v) {
    const std::string k = NormalizeKey(v);
    if (k == "auto") return PaletteMode::Auto;
    if (k == "limited") return PaletteMode::Limited;
    if (k == "fulltone" || k == "full") return PaletteMode::FullTone;
    throw std::runtime_error("unknown palette mode: " + v);
}

void PrintHelp() {
    std::cout
        << "Usage: raster_to_svg --image FILE [--out FILE.svg] [options]\n\n"
        << "Options:\n"
        << "  --preset NAME         auto|flat_logo|illustration|high_fidelity_photo|\n"
        << "                        low_fidelity_photo|3_colors|6_colors|16_colors|\n"
        << "                        shades_of_gray|bw_logo|technical_drawing|line_art\n"
        << "  --mode MODE           auto|flat_graphic|illustration|photo|grayscale|bw|line_art\n"
        << "  --method METHOD       auto|abutting|overlapping\n"
        << "  --seam STRATEGY       none|clipped_seam_strokes|micro_overlap\n"
        << "  --palette MODE        auto|limited|full_tone\n"
        << "  --colors N            max colors in [2, 256] (default: 16)\n"
        << "  --detail V            color detail in [0, 100] (default: 85)\n"
        << "  --threshold N         B&W luminance threshold in [0, 255] (default: 128)\n"
        << "  --fidelity V          path fidelity in [0, 100] (default: 60)\n"
        << "  --corners V           corner sensitivity in [0, 100] (default: 65)\n"
        << "  --noise N             minimum region area in px^2 (default: 8)\n"
        << "  --max-working-dim N   working long-edge cap: 0=auto, >0=px, -1=off (default: 0)\n"
        << "  --max-threads N       worker thread limit: 0=auto (default: 0)\n"
        << "  --max-stroke-width W  maximum centerline stroke width in px (default: 10)\n"
        << "  --no-gradients        disable linear/radial gradient detection\n"
        << "  --no-face-refine      disable per-face local color and gradient polish\n"
        << "  --shapes              enable geometric primitive recognition\n"
        << "  --snap                enable line/arc/upright snapping\n"
        << "  --strokes             enable centerline stroke extraction\n"
        << "  --no-fills            disable filled shapes (with --strokes)\n"
        << "  --ignore-bg           omit border-touching background regions\n"
        << "  --no-grouping         disable semantic <g> containment groups\n"
        << "  --no-polish           disable analytical pixel-coverage curve polish\n"
        << "  --quality             render SVG and print perceptual quality metrics\n"
        << "  --log-level LEVEL     trace|debug|info|warn|error|off (default: warn)\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string input, output, level = "warn";
        VectorizerConfig config;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                PrintHelp();
                return 0;
            }
            if (arg == "--no-gradients") {
                config.detect_gradients = false;
                continue;
            }
            if (arg == "--no-face-refine") {
                config.refine_face_colors = false;
                continue;
            }
            if (arg == "--shapes") {
                config.detect_shapes = true;
                continue;
            }
            if (arg == "--snap") {
                config.snap_curves_to_lines = true;
                continue;
            }
            if (arg == "--strokes") {
                config.create_strokes = true;
                continue;
            }
            if (arg == "--no-fills") {
                config.create_fills = false;
                continue;
            }
            if (arg == "--ignore-bg") {
                config.ignore_background = true;
                continue;
            }
            if (arg == "--no-grouping") {
                config.auto_grouping = false;
                continue;
            }
            if (arg == "--no-polish") {
                config.analytic_polish = false;
                continue;
            }
            if (arg == "--quality") {
                config.compute_quality = true;
                continue;
            }

            if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
            const std::string val = argv[++i];
            if (arg == "--image" || arg == "-i")
                input = val;
            else if (arg == "--out" || arg == "-o")
                output = val;
            else if (arg == "--preset")
                config = VectorizerConfig::FromPresetName(val);
            else if (arg == "--mode")
                config.mode = ParseMode(val);
            else if (arg == "--method")
                config.method = ParseMethod(val);
            else if (arg == "--seam")
                config.seam_strategy = ParseSeam(val);
            else if (arg == "--palette")
                config.palette = ParsePalette(val);
            else if (arg == "--colors")
                config.max_colors = std::stoi(val);
            else if (arg == "--detail")
                config.color_detail = std::stod(val);
            else if (arg == "--threshold")
                config.threshold = std::stoi(val);
            else if (arg == "--fidelity")
                config.path_fidelity = std::stod(val);
            else if (arg == "--corners")
                config.corners = std::stod(val);
            else if (arg == "--noise")
                config.noise_min_area = std::stoi(val);
            else if (arg == "--max-working-dim")
                config.max_working_dim = std::stoi(val);
            else if (arg == "--max-threads")
                config.max_threads = std::stoi(val);
            else if (arg == "--max-stroke-width")
                config.max_stroke_width = std::stod(val);
            else if (arg == "--log-level")
                level = val;
            else
                throw std::runtime_error("unknown option: " + arg);
        }

        if (input.empty()) throw std::runtime_error("--image is required (see --help)");
        if (output.empty()) {
            auto path = std::filesystem::path(input);
            path.replace_extension(".svg");
            output = path.string();
        }

        SetLogLevel(ParseLogLevel(level));
        const auto result = Vectorize(std::filesystem::path(input), config);

        std::ofstream file(output, std::ios::binary);
        if (!file) throw std::runtime_error("cannot open output: " + output);
        file << result.svg;
        file.close();
        if (!file) throw std::runtime_error("failed to write output: " + output);

        if (config.compute_quality && result.quality.computed) {
            std::cout << std::fixed << std::setprecision(3) << "Wrote " << output << " ("
                      << result.num_shapes << " fills, " << result.num_strokes << " strokes, "
                      << result.num_anchors << " anchors, " << result.num_gradients
                      << " gradients, " << result.num_primitives << " primitives)\n"
                      << "Quality (100*OKLab dE): mean=" << result.quality.mean_delta_e
                      << " p95=" << result.quality.p95_delta_e
                      << " p99=" << result.quality.p99_delta_e
                      << " edge=" << result.quality.edge_delta_e
                      << " max_alpha=" << result.quality.max_alpha_error
                      << " half_mean=" << result.quality.half_scale_mean_delta_e << '\n';
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "raster_to_svg: " << e.what() << '\n';
        return 1;
    }
}
