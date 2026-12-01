#include "compose/compose_util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <queue>
#include <unordered_map>
#include <vector>

namespace neroued::vectorizer::detail {
namespace {

/// Fast ray-casting point-in-polygon check against a flattened ring.
bool PointInPoly(Point p, const std::vector<Point>& poly) {
    bool inside    = false;
    const size_t n = poly.size();
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        const Point& a = poly[i];
        const Point& b = poly[j];
        if (((a.y > p.y) != (b.y > p.y)) &&
            (p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y + 1e-18) + a.x)) {
            inside = !inside;
        }
    }
    return inside;
}

/// Representative interior/boundary sample point of a face for hole assignment.
Point FaceSamplePoint(const PlanarMap& map, int fid) {
    const auto& f = map.faces[static_cast<size_t>(fid)];
    // Prefer an actual pixel belonging to this face inside its bounding box
    const int x0 = std::max(0, f.bounds.x);
    const int y0 = std::max(0, f.bounds.y);
    const int x1 = std::min(map.width, f.bounds.x + f.bounds.width);
    const int y1 = std::min(map.height, f.bounds.y + f.bounds.height);
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            if (map.face_map[static_cast<size_t>(y) * map.width + x] == fid)
                return {x + 0.5, y + 0.5};
        }
    }
    return {f.bounds.x + 0.5 * f.bounds.width, f.bounds.y + 0.5 * f.bounds.height};
}

/// Determine how many pixels of face `fid` touch the image canvas border.
int CountBorderTouch(const PlanarMap& map, int fid) {
    const auto& f = map.faces[static_cast<size_t>(fid)];
    if (f.bounds.x > 0 && f.bounds.y > 0 && f.bounds.x + f.bounds.width < map.width &&
        f.bounds.y + f.bounds.height < map.height)
        return 0;
    int cnt = 0;
    for (int x = 0; x < map.width; ++x) {
        if (map.face_map[x] == fid) ++cnt;
        if (map.face_map[static_cast<size_t>(map.height - 1) * map.width + x] == fid) ++cnt;
    }
    for (int y = 1; y + 1 < map.height; ++y) {
        if (map.face_map[static_cast<size_t>(y) * map.width] == fid) ++cnt;
        if (map.face_map[static_cast<size_t>(y) * map.width + (map.width - 1)] == fid) ++cnt;
    }
    return cnt;
}

} // namespace

SvgScene ComposeOverlapping(const ImageData& img, const PlanarMap& map,
                            const std::vector<StrokePath>& strokes,
                            const VectorizerConfig& config) {
    SvgScene scene;
    scene.width  = img.width;
    scene.height = img.height;

    const int n_faces = static_cast<int>(map.faces.size());
    if (n_faces == 0) {
        AppendStrokeShapes(scene, strokes);
        scene.empty = scene.shapes.empty();
        return scene;
    }

    // 1. Build containment tree children lists & bottom-up all-opaque subtree property
    std::vector<std::vector<int>> children(static_cast<size_t>(n_faces));
    std::vector<int> roots;
    for (int f = 0; f < n_faces; ++f) {
        const int p = map.faces[static_cast<size_t>(f)].parent_face;
        if (p >= 0 && p < n_faces)
            children[static_cast<size_t>(p)].push_back(f);
        else
            roots.push_back(f);
    }

    std::vector<uint8_t> subtree_all_opaque(static_cast<size_t>(n_faces), 0);
    std::function<bool(int)> compute_opaque = [&](int f) -> bool {
        const auto& face = map.faces[static_cast<size_t>(f)];
        bool ok          = !face.is_transparent && !face.is_ignored && IsPaintOpaque(face.paint);
        for (int c : children[static_cast<size_t>(f)]) {
            if (!compute_opaque(c)) ok = false;
        }
        subtree_all_opaque[static_cast<size_t>(f)] = ok ? 1 : 0;
        return ok;
    };
    for (int r : roots) compute_opaque(r);

    // 2. Determine which holes of each visible face can be SAFELY DROPPED (filled solid right
    // across!). A hole H of face F is dropped iff EVERY face enclosed inside H (at any nesting
    // depth) is visible & opaque (`subtree_all_opaque == 1`), so painting F solid underneath them
    // is 100% visually identical AND eliminates the interior seam cleanly!
    std::vector<std::vector<uint8_t>> drop_hole(static_cast<size_t>(n_faces));
    for (int f = 0; f < n_faces; ++f) {
        const auto& face = map.faces[static_cast<size_t>(f)];
        const size_t nr  = face.rings.size();
        drop_hole[f].assign(nr, 0);
        if (face.is_transparent || face.is_ignored || nr <= 1) continue;

        const auto& kids = children[static_cast<size_t>(f)];
        if (nr == 2) {
            // Single hole: all direct children of f live inside rings[1]
            bool all_ok = !kids.empty();
            for (int c : kids)
                if (!subtree_all_opaque[static_cast<size_t>(c)]) all_ok = false;
            // Also check faces directly bordering rings[1] (in case of transparent cutout with no
            // child)
            for (const auto& arc : face.rings[1].arcs) {
                const auto& ch = map.chains[static_cast<size_t>(arc.chain)];
                const int nb   = arc.reversed ? ch.right_face : ch.left_face;
                if (nb < 0 || !subtree_all_opaque[static_cast<size_t>(nb)]) all_ok = false;
            }
            drop_hole[f][1] = all_ok ? 1 : 0;
        } else {
            // Multiple holes: assign each direct child to its enclosing hole via ray-cast
            std::vector<std::vector<Point>> hole_polys(nr);
            for (size_t r = 1; r < nr; ++r) {
                hole_polys[r] = FlattenChain(BuildRingCubics(map, face.rings[r]), 0.15);
            }
            std::vector<uint8_t> hole_ok(nr, 1);
            std::vector<uint8_t> hole_has_child(nr, 0);

            // Check direct boundary neighbors of each hole first
            for (size_t r = 1; r < nr; ++r) {
                for (const auto& arc : face.rings[r].arcs) {
                    const auto& ch = map.chains[static_cast<size_t>(arc.chain)];
                    const int nb   = arc.reversed ? ch.right_face : ch.left_face;
                    if (nb < 0 || !subtree_all_opaque[static_cast<size_t>(nb)])
                        hole_ok[r] = 0;
                    else
                        hole_has_child[r] = 1;
                }
            }
            // Check every direct child face
            for (int c : kids) {
                if (subtree_all_opaque[static_cast<size_t>(c)]) continue;
                const Point sp = FaceSamplePoint(map, c);
                for (size_t r = 1; r < nr; ++r) {
                    if (hole_ok[r] && PointInPoly(sp, hole_polys[r])) {
                        hole_ok[r] = 0;
                        break;
                    }
                }
            }
            for (size_t r = 1; r < nr; ++r)
                drop_hole[f][r] = (hole_ok[r] && hole_has_child[r]) ? 1 : 0;
        }
    }

    // 3. Collect T-Junction physical occlusion votes between sibling faces!
    // Map pair (below, above) -> vote count
    std::unordered_map<int64_t, int> occ_votes;
    auto vote_key = [](int a, int b) -> int64_t {
        return (static_cast<int64_t>(a) << 32) | static_cast<uint32_t>(b);
    };

    // Helper: lift two faces to their immediate sibling ancestors sharing the same parent_face
    auto lift_to_siblings = [&](int a, int b) -> std::pair<int, int> {
        if (a < 0 || b < 0 || a == b) return {-1, -1};
        auto ancestors = [&](int f) {
            std::vector<int> chain;
            int guard = 0;
            while (f >= 0 && guard++ < n_faces) {
                chain.push_back(f);
                f = map.faces[static_cast<size_t>(f)].parent_face;
            }
            return chain;
        };
        auto ca = ancestors(a);
        auto cb = ancestors(b);
        std::reverse(ca.begin(), ca.end());
        std::reverse(cb.begin(), cb.end());
        size_t i = 0;
        while (i < ca.size() && i < cb.size() && ca[i] == cb[i]) ++i;
        if (i < ca.size() && i < cb.size()) return {ca[i], cb[i]};
        return {-1, -1};
    };

    for (const auto& j : map.junctions) {
        if (j.occluder_face < 0 || j.t_bar_a < 0 || j.t_bar_b < 0 || j.incident.size() != 3)
            continue;
        const int stem      = 3 - j.t_bar_a - j.t_bar_b;
        const auto& stem_ch = map.chains[static_cast<size_t>(j.incident[stem].first)];
        for (int occluded : {stem_ch.left_face, stem_ch.right_face}) {
            if (occluded < 0 || occluded == j.occluder_face) continue;
            const auto [sa, sb] = lift_to_siblings(occluded, j.occluder_face);
            if (sa >= 0 && sb >= 0 && sa != sb) {
                // Vote: sa painted BELOW sb (sb occludes sa)
                occ_votes[vote_key(sa, sb)] += 1;
            }
        }
    }

    // Precompute lightness & border-touch for sibling tie-breaking
    std::vector<double> face_lightness(static_cast<size_t>(n_faces), 0.5);
    std::vector<int> face_border(static_cast<size_t>(n_faces), 0);
    for (int f = 0; f < n_faces; ++f) {
        face_lightness[f] = SrgbToOkLab(map.faces[f].paint.RepresentativeColor())[0];
        face_border[f]    = CountBorderTouch(map, f);
    }

    // 4. Recursively order siblings using Kahn's topological sort (T-junction occlusion + OKLab
    // lightness)
    auto sort_siblings = [&](std::vector<int>& sibs, bool is_root_level) {
        if (sibs.size() <= 1) return;
        const int m = static_cast<int>(sibs.size());

        // Pin dominant canvas-border background at the very bottom on root level
        int bg_idx   = -1;
        int best_bdr = 0;
        if (is_root_level) {
            const int perim = 2 * (map.width + map.height);
            for (int i = 0; i < m; ++i) {
                const auto& f = map.faces[static_cast<size_t>(sibs[i])];
                if (f.is_transparent || f.is_ignored) continue;
                const int b = face_border[sibs[i]];
                if (b > best_bdr &&
                    (b >= perim / 5 || f.pixel_count >= (map.width * map.height) / 4)) {
                    best_bdr = b;
                    bg_idx   = i;
                }
            }
        }

        // Lightness sorting direction: start from bottom face's lightness end
        const double bg_L        = (bg_idx >= 0) ? face_lightness[sibs[bg_idx]] : 100.0;
        const bool light_to_dark = (bg_L >= 50.0);

        // Build DAG from net occlusion votes
        std::vector<std::vector<int>> adj(static_cast<size_t>(m));
        std::vector<int> indeg(static_cast<size_t>(m), 0);
        for (int i = 0; i < m; ++i) {
            if (i == bg_idx) continue;
            for (int j = i + 1; j < m; ++j) {
                if (j == bg_idx) continue;
                const int fi  = sibs[i];
                const int fj  = sibs[j];
                const int vij = occ_votes.count(vote_key(fi, fj)) ? occ_votes[vote_key(fi, fj)] : 0;
                const int vji = occ_votes.count(vote_key(fj, fi)) ? occ_votes[vote_key(fj, fi)] : 0;
                if (vij > vji) {
                    adj[i].push_back(j);
                    ++indeg[j];
                } else if (vji > vij) {
                    adj[j].push_back(i);
                    ++indeg[i];
                }
            }
        }
        if (bg_idx >= 0) {
            for (int i = 0; i < m; ++i) {
                if (i == bg_idx) continue;
                adj[bg_idx].push_back(i);
                ++indeg[i];
            }
        }

        // Priority tie-breaker: larger/background-like lightness first (painted lower)
        auto lower_key = [&](int idx) -> double {
            if (idx == bg_idx) return -1e9;
            const int fid       = sibs[idx];
            const double L      = face_lightness[fid];
            const double l_rank = light_to_dark ? -L : L;
            // Slight bias to paint much larger areas lower when lightness is similar
            return l_rank - 2.0 * std::log1p(static_cast<double>(map.faces[fid].pixel_count));
        };

        using Item = std::pair<double, int>;
        std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
        for (int i = 0; i < m; ++i)
            if (indeg[i] == 0) pq.emplace(lower_key(i), i);

        std::vector<int> ordered;
        ordered.reserve(static_cast<size_t>(m));
        std::vector<uint8_t> emitted(static_cast<size_t>(m), 0);

        while (static_cast<int>(ordered.size()) < m) {
            if (pq.empty()) {
                // Break any residual 3+ cycle by picking lowest key un-emitted node
                int best  = -1;
                double bk = 1e18;
                for (int i = 0; i < m; ++i) {
                    if (!emitted[i] && lower_key(i) < bk) {
                        bk   = lower_key(i);
                        best = i;
                    }
                }
                if (best < 0) break;
                pq.emplace(bk, best);
            }
            const int u = pq.top().second;
            pq.pop();
            if (emitted[u]) continue;
            emitted[u] = 1;
            ordered.push_back(sibs[u]);
            for (int v : adj[u]) {
                if (--indeg[v] == 0 && !emitted[v]) pq.emplace(lower_key(v), v);
            }
        }
        sibs = std::move(ordered);
    };

    // Emit final bottom-to-top Z-order via DFS of the containment tree
    std::vector<int> final_order;
    final_order.reserve(static_cast<size_t>(n_faces));
    std::function<void(std::vector<int>&, bool)> traverse = [&](std::vector<int>& sibs,
                                                                bool is_root) {
        sort_siblings(sibs, is_root);
        for (int f : sibs) {
            final_order.push_back(f);
            if (!children[static_cast<size_t>(f)].empty())
                traverse(children[static_cast<size_t>(f)], false);
        }
    };
    traverse(roots, true);

    std::vector<int> z_rank(static_cast<size_t>(n_faces), -1);
    for (int rank = 0; rank < static_cast<int>(final_order.size()); ++rank)
        z_rank[static_cast<size_t>(final_order[rank])] = rank;

    // 5. Emit overlapping SVG shapes with safe hole-dropping & clamped side-by-side sibling overlap
    // When the entire canvas is opaque and background is kept, emit the bottom-most solid face's
    // paint as a full-canvas backdrop <rect> so border junctions never leak subpixel alpha
    // pinholes.
    bool all_opaque = true;
    for (int f = 0; f < n_faces; ++f) {
        if (map.faces[f].is_transparent || map.faces[f].is_ignored ||
            !IsPaintOpaque(map.faces[f].paint)) {
            all_opaque = false;
            break;
        }
    }
    if (all_opaque && !config.ignore_background && !final_order.empty()) {
        for (int fid : final_order) {
            if (map.faces[fid].paint.IsSolid()) {
                scene.has_background   = true;
                scene.background_paint = map.faces[fid].paint;
                break;
            }
        }
    }

    std::vector<int> face_to_shape(static_cast<size_t>(n_faces), -1);
    for (int fid : final_order) {
        const auto& face = map.faces[static_cast<size_t>(fid)];
        if (face.is_transparent || face.is_ignored || face.rings.empty()) continue;

        SvgShape sh;
        sh.face_id = fid;
        sh.paint   = face.paint;

        // Count kept rings
        size_t kept_rings = 0;
        for (size_t r = 0; r < face.rings.size(); ++r)
            if (r == 0 || !drop_hole[fid][r]) ++kept_rings;

        // Check if outer ring has any higher adjacent siblings that require side-by-side offset
        const bool opaque       = IsPaintOpaque(face.paint);
        bool outer_needs_offset = false;
        if (opaque) {
            for (const auto& arc : face.rings[0].arcs) {
                const auto& ch  = map.chains[static_cast<size_t>(arc.chain)];
                const int other = arc.reversed ? ch.right_face : ch.left_face;
                if (!ch.on_border && other >= 0 && other != fid &&
                    !map.faces[other].is_transparent && !map.faces[other].is_ignored &&
                    IsPaintOpaque(map.faces[other].paint) && z_rank[other] > z_rank[fid]) {
                    outer_needs_offset = true;
                    break;
                }
            }
        }

        // Preserve exact geometric primitive when outer ring is an un-offset single primitive loop
        if (kept_rings == 1 && !outer_needs_offset && face.rings[0].arcs.size() == 1) {
            const auto& ch = map.chains[static_cast<size_t>(face.rings[0].arcs[0].chain)];
            if (ch.primitive.Valid()) sh.primitive = ch.primitive;
        }

        for (size_t r = 0; r < face.rings.size(); ++r) {
            if (r > 0 && drop_hole[fid][r]) continue; // cleanly dropped hole!
            std::vector<Cubic> sub =
                opaque ? BuildRingCubicsWithOverlap(map, face.rings[r], fid, z_rank, 0.65)
                       : BuildRingCubics(map, face.rings[r]);
            if (!sub.empty()) sh.subpaths.push_back(std::move(sub));
        }
        if (sh.subpaths.empty()) continue;

        if (config.auto_grouping) {
            int p = face.parent_face;
            while (p >= 0 && face_to_shape[p] < 0) p = map.faces[p].parent_face;
            if (p >= 0) sh.parent_shape = face_to_shape[p];
        }

        face_to_shape[fid] = static_cast<int>(scene.shapes.size());
        scene.shapes.push_back(std::move(sh));
    }

    AppendStrokeShapes(scene, strokes);
    scene.empty = scene.shapes.empty() && !scene.has_background;
    return scene;
}

} // namespace neroued::vectorizer::detail
