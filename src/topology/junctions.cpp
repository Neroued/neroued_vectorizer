#include "detail/types.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <vector>

namespace neroued::vectorizer::detail {
namespace {

std::vector<Point> ClipHalfPlane(const std::vector<Point>& poly, Point origin, Vec2 normal) {
    std::vector<Point> out;
    out.reserve(poly.size() + 1);
    for (size_t i = 0; i < poly.size(); ++i) {
        const Point a   = poly[i];
        const Point b   = poly[(i + 1) % poly.size()];
        const double da = (a - origin).dot(normal);
        const double db = (b - origin).dot(normal);
        if (da >= 0.0) out.push_back(a);
        if ((da >= 0.0) != (db >= 0.0)) out.push_back(a + (b - a) * (da / (da - db)));
    }
    return out;
}

double WedgeCoverage(Point pixel_center, Point vertex, Vec2 ray_a, Vec2 ray_b) {
    const bool concave = Cross(ray_a, ray_b) < 0.0;
    if (concave) std::swap(ray_a, ray_b);
    std::vector<Point> poly{{pixel_center.x - 0.5, pixel_center.y - 0.5},
                            {pixel_center.x + 0.5, pixel_center.y - 0.5},
                            {pixel_center.x + 0.5, pixel_center.y + 0.5},
                            {pixel_center.x - 0.5, pixel_center.y + 0.5}};
    poly              = ClipHalfPlane(poly, vertex, {-ray_a.y, ray_a.x});
    poly              = ClipHalfPlane(poly, vertex, {ray_b.y, -ray_b.x});
    const double area = std::clamp(std::abs(PolylineSignedArea(poly)), 0.0, 1.0);
    return concave ? 1.0 - area : area;
}

/// Compute stable outgoing direction from a junction along a chain (measured 1.5..4.5 px away).
Vec2 OutgoingDirection(const BoundaryChain& chain, bool is_end, Point& out_anchor) {
    const auto& pts = chain.samples;
    if (pts.size() < 2) {
        out_anchor = pts.empty() ? Point(0, 0) : pts.front();
        return {1.0, 0.0};
    }
    const Point v = is_end ? pts.back() : pts.front();
    Point far_pt  = is_end ? pts[pts.size() - 2] : pts[1];
    double acc    = 0.0;
    if (!is_end) {
        for (size_t i = 1; i < pts.size(); ++i) {
            acc += Dist(pts[i - 1], pts[i]);
            far_pt = pts[i];
            if (acc >= 2.5) break;
        }
    } else {
        for (size_t i = pts.size() - 1; i-- > 0;) {
            acc += Dist(pts[i + 1], pts[i]);
            far_pt = pts[i];
            if (acc >= 2.5) break;
        }
    }
    out_anchor = far_pt;
    return UnitVec(far_pt - v);
}

} // namespace

void AnalyzeAndRefineJunctions(const ImageData& img, PlanarMap& map) {
    const int w = map.width, h = map.height;

    for (auto& j : map.junctions) {
        if (j.incident.size() < 2) continue;

        struct Ray {
            int chain_id;
            bool is_end;
            int right_face; // face on the CCW-next side (right of outgoing ray in y-down? Check!)
            int left_face;
            Point anchor;
            Vec2 dir;
            double angle;
        };

        std::vector<Ray> rays;
        rays.reserve(j.incident.size());
        for (const auto& [cid, is_end] : j.incident) {
            const auto& c = map.chains[cid];
            if (c.samples.size() < 2) continue;
            Point anchor;
            const Vec2 dir = OutgoingDirection(c, is_end, anchor);
            // Going outward from junction:
            //   if !is_end: moving forward along c -> right = c.right_face, left = c.left_face
            //   if  is_end: moving backward along c -> right = c.left_face, left = c.right_face
            const int rf = is_end ? c.left_face : c.right_face;
            const int lf = is_end ? c.right_face : c.left_face;
            rays.push_back({cid, is_end, rf, lf, anchor, dir, std::atan2(dir.y, dir.x)});
        }
        if (rays.size() < 2) continue;

        // Sort rays by ascending angle in y-down screen coordinates (which is CW on screen;
        // sector from rays[i] to rays[i+1] sweeps the face on the RIGHT of rays[i]).
        std::sort(rays.begin(), rays.end(),
                  [](const Ray& a, const Ray& b) { return a.angle < b.angle; });
        j.incident.clear();
        for (const auto& r : rays) j.incident.emplace_back(r.chain_id, r.is_end);

        // 1. T-Junction Detection & Physical Occlusion Voting
        // At a degree-3 junction, if rays[a] and rays[b] are nearly collinear (dot < -0.94, ~180
        // deg) and share a common continuous face on one side, that face is the physical occluder!
        if (rays.size() == 3) {
            int best_a = -1, best_b = -1;
            double best_dot = -0.94; // cos(160 deg) ~= -0.9397
            for (int a = 0; a < 3; ++a) {
                for (int b = a + 1; b < 3; ++b) {
                    const double dp = rays[a].dir.dot(rays[b].dir);
                    if (dp < best_dot) {
                        best_dot = dp;
                        best_a   = a;
                        best_b   = b;
                    }
                }
            }
            if (best_a >= 0) {
                const int stem = 3 - best_a - best_b;
                // Find the face shared by both bar rays that is NOT adjacent to the stem
                const std::array<int, 2> bar_a_f{rays[best_a].left_face, rays[best_a].right_face};
                const std::array<int, 2> bar_b_f{rays[best_b].left_face, rays[best_b].right_face};
                const std::array<int, 2> stem_f{rays[stem].left_face, rays[stem].right_face};

                int occ = -1;
                for (int fa : bar_a_f) {
                    if (fa < 0) continue;
                    if ((fa == bar_b_f[0] || fa == bar_b_f[1]) && fa != stem_f[0] &&
                        fa != stem_f[1]) {
                        occ = fa;
                        break;
                    }
                }
                if (occ >= 0 && !map.faces[occ].is_transparent) {
                    j.t_bar_a       = best_a;
                    j.t_bar_b       = best_b;
                    j.occluder_face = occ;
                    // Record one of the occluded faces on the stem side
                    if (stem_f[0] >= 0 && stem_f[0] != occ && !map.faces[stem_f[0]].is_transparent)
                        j.occluded_face = stem_f[0];
                    else if (stem_f[1] >= 0 && stem_f[1] != occ &&
                             !map.faces[stem_f[1]].is_transparent)
                        j.occluded_face = stem_f[1];
                }
            }
        }

        // 2. 2D Wedge-Area Subpixel Refinement for high-contrast interior degree >= 3 junctions
        if (j.on_border || rays.size() < 3) continue;

        // Skip smooth-contour or low-contrast artificial junctions
        bool any_smooth_only = true;
        for (const auto& r : rays)
            if (map.chains[r.chain_id].edge_class != EdgeClass::SmoothContour)
                any_smooth_only = false;
        if (any_smooth_only) continue;

        double max_contrast = 0.0;
        for (size_t a = 0; a < rays.size(); ++a) {
            const Premul4 pa = rays[a].right_face < 0
                                   ? Premul4()
                                   : map.faces[rays[a].right_face].paint.PremulAt(j.pos);
            for (size_t b = a + 1; b < rays.size(); ++b) {
                const Premul4 pb = rays[b].right_face < 0
                                       ? Premul4()
                                       : map.faces[rays[b].right_face].paint.PremulAt(j.pos);
                max_contrast     = std::max(max_contrast, cv::norm(pa - pb));
            }
        }
        if (max_contrast < 0.04) continue;

        // Collect pixels in 4x4 window around grid corner belonging to incident faces
        std::vector<int> px_list;
        px_list.reserve(16);
        for (int y = std::max(0, j.grid_pos.y - 2); y < std::min(h, j.grid_pos.y + 2); ++y) {
            for (int x = std::max(0, j.grid_pos.x - 2); x < std::min(w, j.grid_pos.x + 2); ++x) {
                const int fid = map.face_map[static_cast<size_t>(y) * w + x];
                for (const auto& r : rays) {
                    if (r.right_face == fid || r.left_face == fid) {
                        px_list.push_back(y * w + x);
                        break;
                    }
                }
            }
        }
        if (px_list.size() < 4) continue;

        const Point origin(j.grid_pos.x, j.grid_pos.y);
        auto eval_loss = [&](Point v) -> double {
            std::vector<Vec2> dirs;
            dirs.reserve(rays.size());
            for (const auto& r : rays) {
                const Vec2 d = r.anchor - v;
                if (Norm(d) < 0.15) return 1e18;
                dirs.push_back(d);
            }
            // Ensure sectors maintain valid positive winding totaling 2*pi
            double turn = 0.0;
            for (size_t i = 0; i < dirs.size(); ++i) {
                const Vec2& a = dirs[i];
                const Vec2& b = dirs[(i + 1) % dirs.size()];
                double ang    = std::atan2(Cross(a, b), a.dot(b));
                if (ang <= 1e-4) ang += 2.0 * std::numbers::pi;
                turn += ang;
            }
            if (std::abs(turn - 2.0 * std::numbers::pi) > 1e-4) return 1e18;

            double err = 2e-5 * NormSq(v - origin);
            for (int idx : px_list) {
                const Point pc((idx % w) + 0.5, (idx / w) + 0.5);
                Premul4 pred(0, 0, 0, 0);
                for (size_t i = 0; i < rays.size(); ++i) {
                    const int fid = rays[i].right_face;
                    if (fid < 0) continue;
                    const double cov = WedgeCoverage(pc, v, dirs[i], dirs[(i + 1) % dirs.size()]);
                    pred += map.faces[fid].paint.PremulAt(pc) * cov;
                }
                const Premul4 obs = ToPremul(img.Pixel(idx));
                const Premul4 d   = pred - obs;
                err += d.dot(d) + d[3] * d[3];
            }
            return err;
        };

        Point best       = j.pos;
        double best_loss = eval_loss(best);
        for (double step : {0.2, 0.1, 0.05, 0.025}) {
            const Point start = best;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const Point cand = start + Point(dx * step, dy * step);
                    if (std::abs(cand.x - origin.x) > 0.65 || std::abs(cand.y - origin.y) > 0.65)
                        continue;
                    const double e = eval_loss(cand);
                    if (e < best_loss) {
                        best_loss = e;
                        best      = cand;
                    }
                }
            }
        }
        j.pos = best;
        for (const auto& [cid, is_end] : j.incident) {
            auto& samples = map.chains[cid].samples;
            if (!samples.empty()) (is_end ? samples.back() : samples.front()) = j.pos;
        }
    }
}

} // namespace neroued::vectorizer::detail
