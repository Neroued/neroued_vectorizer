#include <neroued/vectorizer/config.h>
#include <neroued/vectorizer/error.h>

#include <algorithm>
#include <cctype>

namespace neroued::vectorizer {

VectorizerConfig VectorizerConfig::FromPreset(TracePreset preset) {
    VectorizerConfig c;
    switch (preset) {
    case TracePreset::Auto:
        c.mode             = TraceMode::Auto;
        c.method           = TraceMethod::Abutting;
        c.seam_strategy    = SeamStrategy::ClippedSeamStrokes;
        c.palette          = PaletteMode::Auto;
        c.color_detail     = 85.0;
        c.path_fidelity    = 60.0;
        c.corners          = 65.0;
        c.noise_min_area   = 8;
        c.detect_gradients = true;
        c.auto_grouping    = true;
        return c;

    case TracePreset::FlatLogo:
        c.mode                 = TraceMode::FlatGraphic;
        c.method               = TraceMethod::Overlapping;
        c.palette              = PaletteMode::Auto;
        c.max_colors           = 12;
        c.path_fidelity        = 65.0;
        c.corners              = 55.0;
        c.noise_min_area       = 4;
        c.detect_gradients     = false;
        c.detect_shapes        = true;
        c.snap_curves_to_lines = true;
        c.auto_grouping        = true;
        return c;

    case TracePreset::Illustration:
        c.mode             = TraceMode::Illustration;
        c.method           = TraceMethod::Overlapping;
        c.palette          = PaletteMode::Auto;
        c.max_colors       = 24;
        c.color_detail     = 80.0;
        c.path_fidelity    = 60.0;
        c.corners          = 60.0;
        c.noise_min_area   = 8;
        c.detect_gradients = true;
        c.auto_grouping    = true;
        return c;

    case TracePreset::HighFidelityPhoto:
        c.mode             = TraceMode::Photo;
        c.method           = TraceMethod::Abutting;
        c.seam_strategy    = SeamStrategy::ClippedSeamStrokes;
        c.palette          = PaletteMode::FullTone;
        c.color_detail     = 85.0;
        c.path_fidelity    = 50.0;
        c.corners          = 50.0;
        c.noise_min_area   = 5;
        c.detect_gradients = true;
        return c;

    case TracePreset::LowFidelityPhoto:
        c.mode             = TraceMode::Photo;
        c.method           = TraceMethod::Overlapping;
        c.palette          = PaletteMode::Limited;
        c.max_colors       = 20;
        c.path_fidelity    = 50.0;
        c.corners          = 50.0;
        c.noise_min_area   = 10;
        c.detect_gradients = true;
        return c;

    case TracePreset::Colors3:
        c.mode             = TraceMode::Illustration;
        c.method           = TraceMethod::Abutting;
        c.palette          = PaletteMode::Limited;
        c.max_colors       = 3;
        c.path_fidelity    = 55.0;
        c.corners          = 55.0;
        c.noise_min_area   = 12;
        c.detect_gradients = false;
        return c;

    case TracePreset::Colors6:
        c.mode             = TraceMode::Illustration;
        c.method           = TraceMethod::Abutting;
        c.palette          = PaletteMode::Limited;
        c.max_colors       = 6;
        c.path_fidelity    = 55.0;
        c.corners          = 55.0;
        c.noise_min_area   = 8;
        c.detect_gradients = false;
        return c;

    case TracePreset::Colors16:
        c.mode             = TraceMode::Illustration;
        c.method           = TraceMethod::Abutting;
        c.palette          = PaletteMode::Limited;
        c.max_colors       = 16;
        c.path_fidelity    = 55.0;
        c.corners          = 55.0;
        c.noise_min_area   = 8;
        c.detect_gradients = false;
        return c;

    case TracePreset::ShadesOfGray:
        c.mode             = TraceMode::Grayscale;
        c.method           = TraceMethod::Overlapping;
        c.palette          = PaletteMode::Limited;
        c.max_colors       = 8;
        c.path_fidelity    = 50.0;
        c.corners          = 50.0;
        c.noise_min_area   = 12;
        c.detect_gradients = true;
        return c;

    case TracePreset::BlackAndWhiteLogo:
        c.mode                 = TraceMode::BlackAndWhite;
        c.method               = TraceMethod::Abutting;
        c.threshold            = 128;
        c.path_fidelity        = 60.0;
        c.corners              = 75.0;
        c.noise_min_area       = 5;
        c.detect_gradients     = false;
        c.snap_curves_to_lines = true;
        c.ignore_background    = true;
        return c;

    case TracePreset::TechnicalDrawing:
        c.mode                 = TraceMode::BlackAndWhite;
        c.method               = TraceMethod::Abutting;
        c.threshold            = 128;
        c.path_fidelity        = 65.0;
        c.corners              = 100.0;
        c.noise_min_area       = 1;
        c.detect_gradients     = false;
        c.snap_curves_to_lines = true;
        c.ignore_background    = true;
        return c;

    case TracePreset::LineArt:
        c.mode              = TraceMode::LineArt;
        c.method            = TraceMethod::Abutting;
        c.threshold         = 128;
        c.path_fidelity     = 60.0;
        c.corners           = 75.0;
        c.noise_min_area    = 10;
        c.detect_gradients  = false;
        c.create_fills      = false;
        c.create_strokes    = true;
        c.max_stroke_width  = 10.0;
        c.ignore_background = true;
        return c;
    }
    return c;
}

VectorizerConfig VectorizerConfig::FromPresetName(const std::string& name) {
    std::string key;
    key.reserve(name.size());
    for (unsigned char ch : name) {
        if (std::isalnum(ch)) key.push_back(static_cast<char>(std::tolower(ch)));
    }
    if (key == "auto" || key == "default") return FromPreset(TracePreset::Auto);
    if (key == "flatlogo" || key == "logo" || key == "flatgraphic")
        return FromPreset(TracePreset::FlatLogo);
    if (key == "illustration" || key == "anime" || key == "artwork")
        return FromPreset(TracePreset::Illustration);
    if (key == "highfidelityphoto" || key == "photo" || key == "photohigh")
        return FromPreset(TracePreset::HighFidelityPhoto);
    if (key == "lowfidelityphoto" || key == "photolow")
        return FromPreset(TracePreset::LowFidelityPhoto);
    if (key == "3colors" || key == "colors3") return FromPreset(TracePreset::Colors3);
    if (key == "6colors" || key == "colors6") return FromPreset(TracePreset::Colors6);
    if (key == "16colors" || key == "colors16") return FromPreset(TracePreset::Colors16);
    if (key == "shadesofgray" || key == "grayscale" || key == "gray")
        return FromPreset(TracePreset::ShadesOfGray);
    if (key == "blackandwhitelogo" || key == "bwlogo" || key == "bw")
        return FromPreset(TracePreset::BlackAndWhiteLogo);
    if (key == "technicaldrawing" || key == "technical" || key == "cad")
        return FromPreset(TracePreset::TechnicalDrawing);
    if (key == "lineart" || key == "outline" || key == "strokes")
        return FromPreset(TracePreset::LineArt);
    throw InputError("unknown vectorization preset: " + name);
}

} // namespace neroued::vectorizer
