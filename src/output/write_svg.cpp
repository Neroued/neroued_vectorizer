#include "detail/svg_number.h"
#include "detail/types.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <numbers>
#include <string>
#include <vector>

namespace neroued::vectorizer::detail {
namespace {

std::string FormatColor(const Color3& c) {
    const double r    = std::clamp(c[0], 0.0, 1.0);
    const double g    = std::clamp(c[1], 0.0, 1.0);
    const double b    = std::clamp(c[2], 0.0, 1.0);
    const double r255 = r * 255.0;
    const double g255 = g * 255.0;
    const double b255 = b * 255.0;
    const int ri      = static_cast<int>(std::lround(r255));
    const int gi      = static_cast<int>(std::lround(g255));
    const int bi      = static_cast<int>(std::lround(b255));
    if (std::abs(r255 - ri) < 0.08 && std::abs(g255 - gi) < 0.08 && std::abs(b255 - bi) < 0.08) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "#%02x%02x%02x", std::clamp(ri, 0, 255),
                      std::clamp(gi, 0, 255), std::clamp(bi, 0, 255));
        return std::string(buf);
    }
    return "rgb(" + SvgNumber(r * 100.0, 4) + "%," + SvgNumber(g * 100.0, 4) + "%," +
           SvgNumber(b * 100.0, 4) + "%)";
}

std::string FormatGradientDef(const Paint& paint, const std::string& id) {
    const bool radial = (paint.kind == PaintKind::RadialGradient);
    std::string text  = radial ? "<radialGradient" : "<linearGradient";
    text += " id=\"" + id + "\" gradientUnits=\"userSpaceOnUse\" color-interpolation=\"sRGB\"";
    if (radial) {
        const double deg = paint.angle * 180.0 / std::numbers::pi;
        text += " cx=\"0\" cy=\"0\" r=\"1\" fx=\"0\" fy=\"0\" gradientTransform=\"translate(" +
                SvgNumber(paint.origin.x, 4) + " " + SvgNumber(paint.origin.y, 4) + ")";
        if (std::abs(deg) > 1e-4) text += " rotate(" + SvgNumber(deg, 4) + ")";
        text += " scale(" + SvgNumber(std::max(paint.radii.x, 1e-4), 4) + " " +
                SvgNumber(std::max(paint.radii.y, 1e-4), 4) + ")\"";
    } else {
        text += " x1=\"" + SvgNumber(paint.origin.x, 4) + "\" y1=\"" +
                SvgNumber(paint.origin.y, 4) + "\" x2=\"" +
                SvgNumber(paint.origin.x + paint.axis.x, 4) + "\" y2=\"" +
                SvgNumber(paint.origin.y + paint.axis.y, 4) + "\"";
    }
    text += ">";
    for (const auto& stop : paint.stops) {
        text += "<stop offset=\"" + SvgNumber(std::clamp(stop.offset, 0.0, 1.0), 4) +
                "\" stop-color=\"" + FormatColor(stop.color) + "\"";
        if (stop.opacity < 0.9999)
            text += " stop-opacity=\"" + SvgNumber(std::clamp(stop.opacity, 0.0, 1.0), 6) + "\"";
        text += "/>";
    }
    text += radial ? "</radialGradient>\n" : "</linearGradient>\n";
    return text;
}

std::string FormatPathData(const std::vector<std::vector<Cubic>>& subpaths, bool close_paths) {
    std::string d;
    for (const auto& sp : subpaths) {
        if (sp.empty()) continue;
        if (!d.empty()) d += ' ';
        const Point start = sp.front().p0;
        d += "M" + SvgNumber(start.x, 3) + " " + SvgNumber(start.y, 3);
        const size_t n = sp.size();
        for (size_t i = 0; i < n; ++i) {
            const Cubic& c = sp[i];
            if (c.is_line) {
                if (close_paths && i + 1 == n && Dist(c.p3, start) < 1e-3) continue;
                d += "L" + SvgNumber(c.p3.x, 3) + " " + SvgNumber(c.p3.y, 3);
            } else {
                d += "C" + SvgNumber(c.p1.x, 3) + " " + SvgNumber(c.p1.y, 3) + " " +
                     SvgNumber(c.p2.x, 3) + " " + SvgNumber(c.p2.y, 3) + " " +
                     SvgNumber(c.p3.x, 3) + " " + SvgNumber(c.p3.y, 3);
            }
        }
        if (close_paths) d += 'Z';
    }
    return d;
}

} // namespace

std::string WriteSvg(const SvgScene& scene) {
    std::string svg = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" +
                      std::to_string(scene.width) + "\" height=\"" + std::to_string(scene.height) +
                      "\" viewBox=\"0 0 " + std::to_string(scene.width) + " " +
                      std::to_string(scene.height) +
                      "\" overflow=\"hidden\" color-interpolation=\"sRGB\" fill-rule=\"nonzero\" "
                      "stroke=\"none\">\n";
    if (scene.empty) return svg + "</svg>\n";

    std::map<std::string, std::string> grad_ids;
    std::string defs;

    auto paint_ref = [&](const Paint& paint, double& solid_opacity) -> std::string {
        solid_opacity = 1.0;
        if (paint.IsSolid()) {
            if (paint.stops.empty()) return "#000000";
            solid_opacity = paint.stops.front().opacity;
            return FormatColor(paint.stops.front().color);
        }
        const std::string key = FormatGradientDef(paint, "");
        auto it               = grad_ids.find(key);
        if (it != grad_ids.end()) return "url(#" + it->second + ")";
        const std::string id = "g" + std::to_string(grad_ids.size());
        grad_ids.emplace(key, id);
        defs += FormatGradientDef(paint, id);
        return "url(#" + id + ")";
    };

    auto emit_shape = [&](const SvgShape& sh, const std::string& indent) -> std::string {
        double p_op            = 1.0;
        const std::string pstr = paint_ref(sh.paint, p_op);
        const double eff_op    = std::clamp(p_op * sh.opacity, 0.0, 1.0);

        if (sh.is_stroke) {
            const bool closed = !sh.subpaths.empty() && !sh.subpaths[0].empty() &&
                                Dist(sh.subpaths[0].front().p0, sh.subpaths[0].back().p3) < 1e-3;
            std::string s = indent + "<path fill=\"none\" stroke=\"" + pstr + "\"";
            if (eff_op < 0.9999) s += " stroke-opacity=\"" + SvgNumber(eff_op, 6) + "\"";
            s += " stroke-width=\"" + SvgNumber(sh.stroke_width, 3) + "\" stroke-linecap=\"" +
                 (sh.square_caps ? "square" : "round") + "\" stroke-linejoin=\"round\" d=\"" +
                 FormatPathData(sh.subpaths, closed) + "\"/>\n";
            return s;
        }

        // Native SVG primitive when available & clean
        if (sh.primitive.Valid() && sh.subpaths.size() == 1) {
            const auto& pr = sh.primitive;
            std::string op =
                eff_op < 0.9999 ? (" fill-opacity=\"" + SvgNumber(eff_op, 6) + "\"") : "";
            const double deg  = pr.rotation * 180.0 / std::numbers::pi;
            std::string xform = std::abs(deg) > 1e-3 ? (" transform=\"rotate(" + SvgNumber(deg, 3) +
                                                        " " + SvgNumber(pr.center.x, 3) + " " +
                                                        SvgNumber(pr.center.y, 3) + ")\"")
                                                     : "";

            if (pr.kind == PrimitiveKind::Circle) {
                return indent + "<circle cx=\"" + SvgNumber(pr.center.x, 3) + "\" cy=\"" +
                       SvgNumber(pr.center.y, 3) + "\" r=\"" + SvgNumber(0.5 * pr.width, 3) +
                       "\" fill=\"" + pstr + "\"" + op + "/>\n";
            }
            if (pr.kind == PrimitiveKind::Ellipse) {
                return indent + "<ellipse cx=\"" + SvgNumber(pr.center.x, 3) + "\" cy=\"" +
                       SvgNumber(pr.center.y, 3) + "\" rx=\"" + SvgNumber(0.5 * pr.width, 3) +
                       "\" ry=\"" + SvgNumber(0.5 * pr.height, 3) + "\"" + xform + " fill=\"" +
                       pstr + "\"" + op + "/>\n";
            }
            if (pr.kind == PrimitiveKind::Rectangle || pr.kind == PrimitiveKind::RoundedRect) {
                std::string s = indent + "<rect x=\"" + SvgNumber(pr.center.x - 0.5 * pr.width, 3) +
                                "\" y=\"" + SvgNumber(pr.center.y - 0.5 * pr.height, 3) +
                                "\" width=\"" + SvgNumber(pr.width, 3) + "\" height=\"" +
                                SvgNumber(pr.height, 3) + "\"";
                if (pr.kind == PrimitiveKind::RoundedRect && pr.radius > 1e-3) {
                    const std::string r = SvgNumber(pr.radius, 3);
                    s += " rx=\"" + r + "\" ry=\"" + r + "\"";
                }
                s += xform + " fill=\"" + pstr + "\"" + op + "/>\n";
                return s;
            }
        }

        std::string s = indent + "<path fill=\"" + pstr + "\"";
        if (eff_op < 0.9999) s += " fill-opacity=\"" + SvgNumber(eff_op, 6) + "\"";
        s += " d=\"" + FormatPathData(sh.subpaths, true) + "\"/>\n";
        return s;
    };

    // 1. Optional clipped seam-sealing under-strokes (emitted behind main fills)
    std::string body;
    if (scene.has_background) {
        double bg_op              = 1.0;
        const std::string bg_fill = paint_ref(scene.background_paint, bg_op);
        body += "<rect width=\"" + std::to_string(scene.width) + "\" height=\"" +
                std::to_string(scene.height) + "\" fill=\"" + bg_fill + "\"";
        if (bg_op < 0.999) body += " fill-opacity=\"" + SvgNumber(bg_op, 4) + "\"";
        body += "/>\n";
    }

    if (!scene.seam_strokes.empty()) {
        if (!scene.opaque_clip.empty()) {
            defs += "<clipPath id=\"opaque\"><path d=\"" + FormatPathData(scene.opaque_clip, true) +
                    "\"/></clipPath>\n";
            body += "<g clip-path=\"url(#opaque)\">\n";
        } else {
            body += "<g>\n";
        }
        for (const auto& st : scene.seam_strokes) body += emit_shape(st, "  ");
        body += "</g>\n";
    }

    // 2. Main shapes (with semantic <g> nesting when containment subtrees are contiguous in
    // Z-order)
    const int n = static_cast<int>(scene.shapes.size());
    std::vector<std::vector<int>> kids(static_cast<size_t>(n));
    bool has_any_parent = false;
    for (int i = 0; i < n; ++i) {
        const int p = scene.shapes[static_cast<size_t>(i)].parent_shape;
        if (p >= 0 && p < i) {
            kids[static_cast<size_t>(p)].push_back(i);
            has_any_parent = true;
        }
    }

    // Verify whether emitting recursively produces the EXACT same sequence 0..n-1
    bool can_nest = false;
    if (has_any_parent) {
        std::vector<int> dfs_seq;
        dfs_seq.reserve(static_cast<size_t>(n));
        std::function<void(int)> check_dfs = [&](int u) {
            dfs_seq.push_back(u);
            for (int c : kids[static_cast<size_t>(u)]) check_dfs(c);
        };
        for (int i = 0; i < n; ++i) {
            const int p = scene.shapes[static_cast<size_t>(i)].parent_shape;
            if (p < 0 || p >= i) check_dfs(i);
        }
        can_nest = (static_cast<int>(dfs_seq.size()) == n);
        if (can_nest) {
            for (int i = 0; i < n; ++i) {
                if (dfs_seq[static_cast<size_t>(i)] != i) {
                    can_nest = false;
                    break;
                }
            }
        }
    }

    if (can_nest) {
        std::function<void(int, int)> emit_tree = [&](int u, int depth) {
            const std::string ind(static_cast<size_t>(depth) * 2, ' ');
            const bool wrap = !kids[static_cast<size_t>(u)].empty();
            if (wrap) body += ind + "<g>\n";
            body += emit_shape(scene.shapes[static_cast<size_t>(u)], wrap ? (ind + "  ") : ind);
            for (int c : kids[static_cast<size_t>(u)]) emit_tree(c, wrap ? depth + 1 : depth);
            if (wrap) body += ind + "</g>\n";
        };
        for (int i = 0; i < n; ++i) {
            const int p = scene.shapes[static_cast<size_t>(i)].parent_shape;
            if (p < 0 || p >= i) emit_tree(i, 0);
        }
    } else {
        for (int i = 0; i < n; ++i) body += emit_shape(scene.shapes[static_cast<size_t>(i)], "");
    }

    // 3. Optional luminance <mask id="alpha">
    std::string mask_attr;
    if (scene.uses_alpha_mask && !scene.alpha_mask_shapes.empty()) {
        std::string mask_body;
        for (const auto& msh : scene.alpha_mask_shapes) mask_body += emit_shape(msh, "  ");
        defs += "<mask id=\"alpha\" maskUnits=\"userSpaceOnUse\" "
                "maskContentUnits=\"userSpaceOnUse\" x=\"0\" y=\"0\" width=\"" +
                std::to_string(scene.width) + "\" height=\"" + std::to_string(scene.height) +
                "\" color-interpolation=\"sRGB\" style=\"mask-type:luminance\">\n" + mask_body +
                "</mask>\n";
        mask_attr = " mask=\"url(#alpha)\"";
    }

    if (!defs.empty()) svg += "<defs>\n" + defs + "</defs>\n";
    if (!mask_attr.empty()) {
        svg += "<g" + mask_attr + ">\n" + body + "</g>\n";
    } else {
        svg += body;
    }
    svg += "</svg>\n";
    return svg;
}

} // namespace neroued::vectorizer::detail
