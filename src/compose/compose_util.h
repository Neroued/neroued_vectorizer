#pragma once

#include "detail/types.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace neroued::vectorizer::detail {

inline bool IsPaintOpaque(const Paint& p) {
    if (p.stops.empty()) return false;
    for (const auto& s : p.stops)
        if (s.opacity < 0.985) return false;
    return true;
}

/// Conservative local thickness estimate of a face (pixels), preventing overlap poke-through.
inline double EstimateFaceMinThickness(const Face& f) {
    const double min_dim = static_cast<double>(std::min(f.bounds.width, f.bounds.height));
    if (min_dim <= 0.0 || f.pixel_count <= 0) return 0.0;
    const double max_dim = static_cast<double>(std::max(f.bounds.width, f.bounds.height));
    // For elongated strokes, area / length gives mean thickness
    const double avg_thick = static_cast<double>(f.pixel_count) / std::max(max_dim, 1.0);
    return std::min(min_dim, std::max(1.0, avg_thick));
}

/// Outward normal pointing to the LEFT of a directed tangent in y-down screen coordinates
/// (i.e. outward from face F on the right toward adjacent face G on the left).
inline Vec2 OutwardNormal(Vec2 tangent) {
    const Vec2 u = UnitVec(tangent);
    return {u.y, -u.x};
}

/// Offset a sequence of oriented cubics outward (toward left adjacent face) by distance `dist`,
/// tapering cleanly to 0 at pinned ends (`pin_start` / `pin_end`) while keeping interior sealed.
inline std::vector<Cubic> OffsetOrientedArc(const std::vector<Cubic>& segs, double dist,
                                            bool pin_start, bool pin_end) {
    if (segs.empty() || dist <= 1e-4) return segs;
    const size_t n         = segs.size();
    std::vector<Cubic> out = segs;

    // Precompute per-anchor outward normals (averaged across adjacent segments)
    std::vector<Vec2> normals(n + 1, {0.0, 0.0});
    for (size_t i = 0; i < n; ++i) {
        Vec2 d0 = segs[i].Deriv(0.0);
        if (NormSq(d0) < 1e-12) d0 = segs[i].p3 - segs[i].p0;
        Vec2 d1 = segs[i].Deriv(1.0);
        if (NormSq(d1) < 1e-12) d1 = segs[i].p3 - segs[i].p0;
        normals[i] += OutwardNormal(d0);
        normals[i + 1] += OutwardNormal(d1);
    }
    for (auto& nv : normals) nv = UnitVec(nv);

    // Compute per-anchor offset weight (0 at pinned endpoints, 1 inside)
    std::vector<double> w(n + 1, 1.0);
    if (pin_start) w[0] = 0.0;
    if (pin_end) w[n] = 0.0;

    for (size_t i = 0; i < n; ++i) {
        const Cubic& c  = segs[i];
        const Vec2 off0 = normals[i] * (dist * w[i]);
        const Vec2 off1 = normals[i + 1] * (dist * w[i + 1]);

        Vec2 dm = c.Deriv(0.5);
        if (NormSq(dm) < 1e-12) dm = c.p3 - c.p0;
        const Vec2 nm = OutwardNormal(dm);

        Cubic oc;
        oc.p0      = c.p0 + off0;
        oc.p3      = c.p3 + off1;
        oc.p1      = c.p1 + off0;
        oc.p2      = c.p2 + off1;
        oc.is_line = c.is_line && std::abs(w[i] - w[i + 1]) < 1e-6 &&
                     std::abs(normals[i].dot(normals[i + 1]) - 1.0) < 1e-4;

        // If either endpoint was pinned to 0, still arch midpoint smoothly into the upper face
        // so the seam between endpoints is completely sealed!
        if (w[i] < 0.99 || w[i + 1] < 0.99) {
            const double len = Dist(c.p0, c.p3);
            if (len > 0.75) {
                const Point target_mid = c.At(0.5) + nm * dist;
                const Vec2 cur_mid     = oc.At(0.5);
                const Vec2 delta       = target_mid - cur_mid;
                // B1(0.5) + B2(0.5) = 3/4, so shifting p1 and p2 by (4/3)*delta hits target_mid
                const Vec2 shift = delta * (4.0 / 3.0);
                // Clamp handle shift so short arcs never loop back
                const double sl    = Norm(shift);
                const double cap   = std::min(1.8 * dist, 0.35 * len);
                const Vec2 clamped = (sl > cap && sl > 1e-9) ? (shift * (cap / sl)) : shift;
                oc.p1 += clamped;
                oc.p2 += clamped;
                oc.is_line = false;
            }
        }
        out[i] = oc;
    }
    return out;
}

/// Assemble exact cubics for a Ring directly from canonical map.chains.
inline std::vector<Cubic> BuildRingCubics(const PlanarMap& map, const Ring& ring) {
    std::vector<Cubic> path;
    for (const auto& arc : ring.arcs) {
        const auto& ch = map.chains[static_cast<size_t>(arc.chain)];
        if (ch.curves.empty()) continue;
        if (!arc.reversed) {
            path.insert(path.end(), ch.curves.begin(), ch.curves.end());
        } else {
            auto rev = ReverseCubics(ch.curves);
            path.insert(path.end(), rev.begin(), rev.end());
        }
    }
    // Enforce exact closure between consecutive segments
    const size_t n = path.size();
    for (size_t i = 0; i < n; ++i) {
        const Point next_p0 = path[(i + 1) % n].p0;
        if (Dist(path[i].p3, next_p0) > 1e-7) {
            path[i].p3 = next_p0;
            if (path[i].is_line) path[i] = Cubic::MakeLine(path[i].p0, path[i].p3);
        }
    }
    return path;
}

/// Append extracted centerline strokes as top-level SVG stroke shapes.
inline void AppendStrokeShapes(SvgScene& scene, const std::vector<StrokePath>& strokes) {
    for (const auto& sp : strokes) {
        if (sp.curves.empty()) continue;
        SvgShape sh;
        sh.paint        = sp.paint;
        sh.is_stroke    = true;
        sh.stroke_width = sp.width;
        sh.square_caps  = sp.square_caps;
        sh.subpaths.push_back(sp.curves);
        scene.shapes.push_back(std::move(sh));
    }
}

/// Check if a junction is strictly safe to offset face `f` outward (every other incident face
/// is visible, opaque, and strictly painted above `f` in z_rank, and junction is not on border).
inline bool IsJunctionSafeToOffset(const PlanarMap& map, int jid, int face_id,
                                   const std::vector<int>& z_rank) {
    if (jid < 0) return false;
    const auto& j = map.junctions[static_cast<size_t>(jid)];
    if (j.on_border) return false;
    const int my_z = z_rank[static_cast<size_t>(face_id)];
    for (const auto& inc : j.incident) {
        const auto& ch = map.chains[static_cast<size_t>(inc.first)];
        for (int fid : {ch.left_face, ch.right_face}) {
            if (fid == face_id) continue;
            if (fid < 0) return false;
            const auto& f = map.faces[static_cast<size_t>(fid)];
            if (f.is_transparent || f.is_ignored || !IsPaintOpaque(f.paint)) return false;
            if (z_rank[static_cast<size_t>(fid)] <= my_z) return false;
        }
    }
    return true;
}

/// Assemble a Ring with selective outward analytic normal offset along arcs shared with higher
/// opaque faces (`z_rank[other] > z_rank[face_id]`).
inline std::vector<Cubic> BuildRingCubicsWithOverlap(const PlanarMap& map, const Ring& ring,
                                                     int face_id, const std::vector<int>& z_rank,
                                                     double max_offset) {
    const int my_z = z_rank[static_cast<size_t>(face_id)];
    std::vector<Cubic> path;

    for (const auto& arc : ring.arcs) {
        const auto& ch = map.chains[static_cast<size_t>(arc.chain)];
        if (ch.curves.empty()) continue;

        std::vector<Cubic> segs = arc.reversed ? ReverseCubics(ch.curves) : ch.curves;
        const int other         = arc.reversed ? ch.right_face : ch.left_face;

        bool do_offset = false;
        double d       = 0.0;
        if (!ch.on_border && other >= 0 && other != face_id) {
            const auto& of = map.faces[static_cast<size_t>(other)];
            if (!of.is_transparent && !of.is_ignored && IsPaintOpaque(of.paint) &&
                z_rank[static_cast<size_t>(other)] > my_z) {
                const double thick = EstimateFaceMinThickness(of);
                d                  = std::min(max_offset, 0.35 * thick);
                if (d >= 0.08) do_offset = true;
            }
        }

        if (do_offset) {
            if (ch.closed) {
                segs = OffsetOrientedArc(segs, d, false, false);
            } else {
                const int j_start    = arc.reversed ? ch.end_junction : ch.start_junction;
                const int j_end      = arc.reversed ? ch.start_junction : ch.end_junction;
                const bool pin_start = !IsJunctionSafeToOffset(map, j_start, face_id, z_rank);
                const bool pin_end   = !IsJunctionSafeToOffset(map, j_end, face_id, z_rank);
                segs                 = OffsetOrientedArc(segs, d, pin_start, pin_end);
            }
        }

        // Stitch smoothly if endpoints drifted slightly at an unpinned interior junction
        if (!path.empty() && Dist(path.back().p3, segs.front().p0) > 1e-5) {
            path.push_back(Cubic::MakeLine(path.back().p3, segs.front().p0));
        }
        path.insert(path.end(), segs.begin(), segs.end());
    }

    if (path.size() >= 2 && Dist(path.back().p3, path.front().p0) > 1e-5) {
        path.push_back(Cubic::MakeLine(path.back().p3, path.front().p0));
    }
    return path;
}

} // namespace neroued::vectorizer::detail
