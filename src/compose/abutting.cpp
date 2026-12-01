#include "compose/compose_util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace neroued::vectorizer::detail {
namespace {

/// Build exact outer silhouette of all opaque visible faces for clipping seam strokes.
std::vector<std::vector<Cubic>> BuildOpaqueClipSilhouette(const PlanarMap& map,
                                                          const std::vector<uint8_t>& is_opaque) {
    std::vector<std::vector<Cubic>> loops;

    struct DirArc {
        int chain_id;
        bool reversed;
        int start_j;
        int end_j;
        bool used = false;
    };

    std::vector<DirArc> open_arcs;
    std::unordered_map<int, std::vector<int>> outgoing;

    for (const auto& ch : map.chains) {
        if (ch.curves.empty()) continue;
        const bool r_op =
            (ch.right_face >= 0) && (is_opaque[static_cast<size_t>(ch.right_face)] != 0);
        const bool l_op =
            (ch.left_face >= 0) && (is_opaque[static_cast<size_t>(ch.left_face)] != 0);
        if (r_op == l_op) continue; // interior seam or fully transparent edge

        const bool rev = !r_op; // keep opaque face on the RIGHT
        if (ch.closed) {
            loops.push_back(rev ? ReverseCubics(ch.curves) : ch.curves);
        } else {
            const int sj  = rev ? ch.end_junction : ch.start_junction;
            const int ej  = rev ? ch.start_junction : ch.end_junction;
            const int idx = static_cast<int>(open_arcs.size());
            open_arcs.push_back({ch.id, rev, sj, ej, false});
            outgoing[sj].push_back(idx);
        }
    }

    // Trace closed loops from directed open boundary arcs
    for (size_t i = 0; i < open_arcs.size(); ++i) {
        if (open_arcs[i].used) continue;
        std::vector<Cubic> loop;
        int cur           = static_cast<int>(i);
        const int start_j = open_arcs[i].start_j;
        size_t guard      = 0;
        while (cur >= 0 && !open_arcs[cur].used && guard <= open_arcs.size()) {
            ++guard;
            open_arcs[cur].used = true;
            const auto& ch      = map.chains[static_cast<size_t>(open_arcs[cur].chain_id)];
            auto segs           = open_arcs[cur].reversed ? ReverseCubics(ch.curves) : ch.curves;
            loop.insert(loop.end(), segs.begin(), segs.end());
            const int next_j = open_arcs[cur].end_j;
            if (next_j == start_j) break;
            int next_arc = -1;
            auto it      = outgoing.find(next_j);
            if (it != outgoing.end()) {
                for (int cand : it->second) {
                    if (!open_arcs[cand].used) {
                        next_arc = cand;
                        break;
                    }
                }
            }
            cur = next_arc;
        }
        if (!loop.empty()) loops.push_back(std::move(loop));
    }

    return loops;
}

} // namespace

SvgScene ComposeAbutting(const ImageData& img, const PlanarMap& map,
                         const std::vector<StrokePath>& strokes, const VectorizerConfig& config) {
    SvgScene scene;
    scene.width  = img.width;
    scene.height = img.height;

    const int n_faces = static_cast<int>(map.faces.size());
    std::vector<uint8_t> is_visible(static_cast<size_t>(n_faces), 0);
    std::vector<uint8_t> is_opaque(static_cast<size_t>(n_faces), 0);
    bool all_opaque = true;

    for (int f = 0; f < n_faces; ++f) {
        const auto& face = map.faces[static_cast<size_t>(f)];
        if (face.is_transparent || face.is_ignored || face.rings.empty()) {
            all_opaque = false;
            continue;
        }
        is_visible[f] = 1;
        if (IsPaintOpaque(face.paint))
            is_opaque[f] = 1;
        else
            all_opaque = false;
    }

    // Order faces by containment depth (parents before children), then descending area
    std::vector<int> depth(static_cast<size_t>(n_faces), 0);
    for (int f = 0; f < n_faces; ++f) {
        int d = 0, p = map.faces[f].parent_face;
        while (p >= 0 && d < n_faces) {
            ++d;
            p = map.faces[p].parent_face;
        }
        depth[f] = d;
    }

    std::vector<int> order;
    order.reserve(static_cast<size_t>(n_faces));
    for (int f = 0; f < n_faces; ++f)
        if (is_visible[f]) order.push_back(f);

    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (depth[a] != depth[b]) return depth[a] < depth[b];
        if (map.faces[a].pixel_count != map.faces[b].pixel_count)
            return map.faces[a].pixel_count > map.faces[b].pixel_count;
        return a < b;
    });

    std::vector<int> z_rank(static_cast<size_t>(n_faces), -1);
    std::vector<int> face_to_shape(static_cast<size_t>(n_faces), -1);
    for (int rank = 0; rank < static_cast<int>(order.size()); ++rank)
        z_rank[static_cast<size_t>(order[rank])] = rank;

    // Emit watertight shapes
    const bool micro_overlap = (config.seam_strategy == SeamStrategy::MicroOverlap);

    // When the entire canvas is 100% opaque and background is kept, emit the largest solid face's
    // color as a full-canvas backdrop <rect> so downscaled AA rendering never leaks transparent
    // alpha pinholes between subpixel abutting shapes (e.g. half-scale checkerboards).
    if (all_opaque && !config.ignore_background && !order.empty()) {
        int best_bg = order.front();
        for (int fid : order) {
            if (map.faces[fid].paint.IsSolid() &&
                map.faces[fid].pixel_count > map.faces[best_bg].pixel_count) {
                best_bg = fid;
            }
        }
        if (map.faces[best_bg].paint.IsSolid()) {
            scene.has_background   = true;
            scene.background_paint = map.faces[best_bg].paint;
        }
    }

    // Helper: key for merging disjoint same-color non-nested faces into a single compound <path>
    // so SVG renderers rasterize touching same-color corners (e.g. checkerboards, text) in ONE
    // pass without sequential SrcOver alpha darkening at half-scale!
    auto solid_merge_key = [](const Paint& p, int parent_shape) -> std::string {
        if (!p.IsSolid() || p.stops.empty()) return {};
        const auto& s = p.stops.front();
        return std::to_string(parent_shape) + ":" +
               std::to_string(std::lround(s.color[0] * 10000.0)) + "," +
               std::to_string(std::lround(s.color[1] * 10000.0)) + "," +
               std::to_string(std::lround(s.color[2] * 10000.0)) + "," +
               std::to_string(std::lround(s.opacity * 10000.0));
    };

    // Identify faces that have visible children (so we don't merge a parent container into a
    // sibling)
    std::vector<uint8_t> has_visible_child(static_cast<size_t>(n_faces), 0);
    for (int fid : order) {
        int p = map.faces[fid].parent_face;
        while (p >= 0 && !is_visible[p]) p = map.faces[p].parent_face;
        if (p >= 0) has_visible_child[p] = 1;
    }

    std::unordered_map<std::string, int> merge_bucket;

    for (int fid : order) {
        const auto& face = map.faces[static_cast<size_t>(fid)];
        SvgShape sh;
        sh.face_id = fid;
        sh.paint   = face.paint;

        // Check for single-loop recognized geometric primitive (only when not distorting with
        // micro-overlap)
        if (!micro_overlap && face.rings.size() == 1 && face.rings[0].arcs.size() == 1) {
            const auto& ch = map.chains[static_cast<size_t>(face.rings[0].arcs[0].chain)];
            if (ch.primitive.Valid()) sh.primitive = ch.primitive;
        }

        for (const auto& ring : face.rings) {
            std::vector<Cubic> sub = (micro_overlap && is_opaque[fid])
                                         ? BuildRingCubicsWithOverlap(map, ring, fid, z_rank, 0.28)
                                         : BuildRingCubics(map, ring);
            if (!sub.empty()) sh.subpaths.push_back(std::move(sub));
        }
        if (sh.subpaths.empty()) continue;

        if (config.auto_grouping) {
            int p = face.parent_face;
            while (p >= 0 && face_to_shape[p] < 0) p = map.faces[p].parent_face;
            if (p >= 0) sh.parent_shape = face_to_shape[p];
        }

        // Merge disjoint leaf solid shapes sharing identical paint & parent into a compound <path>
        if (!micro_overlap && !sh.primitive.Valid() && !has_visible_child[fid] &&
            sh.paint.IsSolid()) {
            const std::string key = solid_merge_key(sh.paint, sh.parent_shape);
            auto it               = merge_bucket.find(key);
            if (it != merge_bucket.end()) {
                auto& target = scene.shapes[static_cast<size_t>(it->second)];
                for (auto& sp : sh.subpaths) target.subpaths.push_back(std::move(sp));
                face_to_shape[fid] = it->second;
                continue;
            }
            const int idx      = static_cast<int>(scene.shapes.size());
            merge_bucket[key]  = idx;
            face_to_shape[fid] = idx;
            scene.shapes.push_back(std::move(sh));
            continue;
        }

        face_to_shape[fid] = static_cast<int>(scene.shapes.size());
        scene.shapes.push_back(std::move(sh));
    }

    // Optional clipped seam-sealing under-strokes (completely hidden behind exact watertight fills,
    // eliminates sub-pixel renderer AA background bleed between abutting faces!).
    // Merge same-paint interior seam strokes into a single compound <path> per paint to avoid
    // 10k-50k redundant DOM nodes on complex artwork.
    if (config.seam_strategy == SeamStrategy::ClippedSeamStrokes && scene.shapes.size() > 1) {
        std::unordered_map<std::string, int> seam_bucket;
        for (const auto& ch : map.chains) {
            if (ch.on_border || ch.curves.empty()) continue;
            const int rf = ch.right_face;
            const int lf = ch.left_face;
            if (rf < 0 || lf < 0 || rf == lf) continue;
            if (!is_opaque[rf] || !is_opaque[lf]) continue;

            // Skip seam under-strokes on pure integer-aligned Hard pixel-grid edges (zero AA gap
            // and avoids polluting 1px checkerboards / pixel-art half-scale downsampling!)
            if (ch.edge_class == EdgeClass::Hard) {
                bool axis_int = true;
                for (const auto& c : ch.curves) {
                    if (!c.is_line ||
                        (std::abs(c.p0.x - c.p3.x) > 1e-3 && std::abs(c.p0.y - c.p3.y) > 1e-3) ||
                        std::abs(c.p0.x - std::round(c.p0.x)) > 1e-3 ||
                        std::abs(c.p0.y - std::round(c.p0.y)) > 1e-3 ||
                        std::abs(c.p3.x - std::round(c.p3.x)) > 1e-3 ||
                        std::abs(c.p3.y - std::round(c.p3.y)) > 1e-3) {
                        axis_int = false;
                        break;
                    }
                }
                if (axis_int) continue;
            }

            // Paint under-stroke in the bottom face's paint so it blends with the lower layer
            const int bottom_f = (z_rank[rf] < z_rank[lf]) ? rf : lf;
            const auto& paint  = map.faces[static_cast<size_t>(bottom_f)].paint;

            std::string skey;
            if (paint.IsSolid()) {
                skey = "S:" + solid_merge_key(paint, 0);
            } else {
                skey = "G:" + std::to_string(bottom_f);
            }

            auto it = seam_bucket.find(skey);
            if (it != seam_bucket.end()) {
                scene.seam_strokes[static_cast<size_t>(it->second)].subpaths.push_back(ch.curves);
            } else {
                SvgShape seam;
                seam.face_id      = bottom_f;
                seam.paint        = paint;
                seam.is_stroke    = true;
                seam.stroke_width = 1.25;
                seam.subpaths.push_back(ch.curves);
                seam_bucket[skey] = static_cast<int>(scene.seam_strokes.size());
                scene.seam_strokes.push_back(std::move(seam));
            }
        }

        if (!scene.seam_strokes.empty() && !all_opaque) {
            scene.opaque_clip = BuildOpaqueClipSilhouette(map, is_opaque);
        }
    }

    AppendStrokeShapes(scene, strokes);
    scene.empty = scene.shapes.empty() && !scene.has_background;
    return scene;
}

} // namespace neroued::vectorizer::detail
