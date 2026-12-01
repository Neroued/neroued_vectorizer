#include "detail/types.h"

#include <neroued/vectorizer/error.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <queue>
#include <unordered_map>
#include <vector>

namespace neroued::vectorizer::detail {

// Implemented in subpixel_crack.cpp
void PositionCrackChains(const ImageData& img, const LabelField& field, PlanarMap& map,
                         const VectorizerConfig& config, TraceMode resolved_mode);
void PositionSoftChains(const ImageData& img, const SoftField& soft, PlanarMap& map);

namespace {

struct HalfEdge {
    int from     = -1;
    int to       = -1;
    int face     = -1; // face on the RIGHT of this directed edge (y-down screen coords)
    int dir      = 0;  // 0=R, 1=D, 2=L, 3=U
    int next     = -1;
    int chain    = -1;
    bool forward = false;
};

struct CornerNode {
    std::array<int, 4> out{{-1, -1, -1, -1}};
    int degree = 0;
};

PlanarMap BuildTopologyFromLabelGrid(int w, int h, const std::vector<int>& labels,
                                     const std::vector<Paint>& paints, bool ignore_background) {
    PlanarMap map;
    map.width      = w;
    map.height     = h;
    const size_t n = static_cast<size_t>(w) * h;
    map.face_map.assign(n, -1);

    // 1. 4-connected components -> Faces (including transparent label = -1 as explicit faces)
    std::vector<int> queue;
    queue.reserve(1024);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t start = static_cast<size_t>(y) * w + x;
            if (map.face_map[start] >= 0) continue;

            Face face;
            face.id             = static_cast<int>(map.faces.size());
            face.label          = labels[start];
            face.is_transparent = (face.label == kTransparentLabel);
            face.bounds         = {x, y, 1, 1};
            if (!face.is_transparent && face.label >= 0 &&
                face.label < static_cast<int>(paints.size())) {
                face.paint = paints[face.label];
            } else {
                face.paint = Paint::MakeSolid({0.0, 0.0, 0.0}, 0.0);
            }

            map.face_map[start] = face.id;
            queue.clear();
            queue.push_back(static_cast<int>(start));
            for (size_t qi = 0; qi < queue.size(); ++qi) {
                const int idx = queue[qi];
                const int px = idx % w, py = idx / w;
                face.bounds |= cv::Rect(px, py, 1, 1);
                auto visit = [&](int nx, int ny) {
                    const int j = ny * w + nx;
                    if (map.face_map[j] < 0 && labels[j] == face.label) {
                        map.face_map[j] = face.id;
                        queue.push_back(j);
                    }
                };
                if (px > 0) visit(px - 1, py);
                if (px + 1 < w) visit(px + 1, py);
                if (py > 0) visit(px, py - 1);
                if (py + 1 < h) visit(px, py + 1);
            }
            face.pixel_count = static_cast<int>(queue.size());
            map.faces.push_back(std::move(face));
        }
    }

    // Optional ignore_background: mark the dominant border-touching opaque label's border faces
    if (ignore_background && !map.faces.empty()) {
        std::map<int, int> border_label_counts;
        std::vector<uint8_t> touches_border(map.faces.size(), 0);
        auto mark_border = [&](int x, int y) {
            const int fid = map.face_map[static_cast<size_t>(y) * w + x];
            if (fid < 0 || map.faces[fid].is_transparent) return;
            touches_border[fid] = 1;
            border_label_counts[map.faces[fid].label] += 1;
        };
        for (int x = 0; x < w; ++x) {
            mark_border(x, 0);
            mark_border(x, h - 1);
        }
        for (int y = 1; y + 1 < h; ++y) {
            mark_border(0, y);
            mark_border(w - 1, y);
        }
        int bg_label = -1, bg_cnt = 0;
        for (const auto& [lbl, cnt] : border_label_counts) {
            if (cnt > bg_cnt) {
                bg_cnt   = cnt;
                bg_label = lbl;
            }
        }
        if (bg_label >= 0) {
            for (auto& f : map.faces) {
                if (!f.is_transparent && f.label == bg_label && touches_border[f.id]) {
                    f.is_ignored = true;
                }
            }
        }
    }

    // 2. Build Half-Edge rotation system on (w+1) x (h+1) corner grid
    // Convention (y-down): walking forward keeps `face` on the RIGHT.
    //   dir 0 (R: +1, 0): (x,y)->(x+1,y), right = pixel(x,y),   left = pixel(x,y-1)
    //   dir 1 (D: 0, +1): (x,y)->(x,y+1), right = pixel(x-1,y), left = pixel(x,y)
    //   dir 2 (L: -1, 0): (x+1,y)->(x,y), right = pixel(x,y-1), left = pixel(x,y)
    //   dir 3 (U: 0, -1): (x,y+1)->(x,y), right = pixel(x,y),   left = pixel(x-1,y)
    const int stride = w + 1;
    std::vector<CornerNode> corners(static_cast<size_t>(w + 1) * (h + 1));
    std::vector<HalfEdge> edges;
    edges.reserve(n * 2);

    auto add_pair = [&](int u, int v, int right_face, int left_face, int dir) {
        const int id = static_cast<int>(edges.size());
        edges.push_back({u, v, right_face, dir, -1, -1, false});
        edges.push_back({v, u, left_face, (dir + 2) & 3, -1, -1, false});
        corners[u].out[dir]           = id;
        corners[v].out[(dir + 2) & 3] = id + 1;
        ++corners[u].degree;
        ++corners[v].degree;
    };

    for (int y = 0; y <= h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int above = y == 0 ? -1 : map.face_map[static_cast<size_t>(y - 1) * w + x];
            const int below = y == h ? -1 : map.face_map[static_cast<size_t>(y) * w + x];
            if (above != below) add_pair(y * stride + x, y * stride + x + 1, below, above, 0);
        }
    }
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x <= w; ++x) {
            const int left  = x == 0 ? -1 : map.face_map[static_cast<size_t>(y) * w + x - 1];
            const int right = x == w ? -1 : map.face_map[static_cast<size_t>(y) * w + x];
            if (left != right) add_pair(y * stride + x, (y + 1) * stride + x, left, right, 1);
        }
    }

    // Link next pointers using strict right-turn priority (keeps 4-connected diagonal pixels
    // apart!) Arriving at v along `dir`, checking outgoing turns in order: right (+1), straight
    // (0), left (+3), back (+2).
    constexpr std::array<int, 4> kTurnOrder{1, 0, 3, 2};
    for (auto& e : edges) {
        const auto& v = corners[e.to];
        for (int delta : kTurnOrder) {
            const int ndir = (e.dir + delta) & 3;
            const int cand = v.out[ndir];
            if (cand >= 0 && edges[cand].face == e.face) {
                e.next = cand;
                break;
            }
        }
        if (e.next < 0) throw InternalError("invalid planar half-edge rotation system");
    }

    // Mark junction vertices: degree != 2, or the 4 image frame corners
    std::vector<int> vertex_junction(corners.size(), -1);
    auto is_frame_corner = [&](int vx, int vy) {
        return (vx == 0 || vx == w) && (vy == 0 || vy == h);
    };
    auto is_junction_vertex = [&](int vid) -> bool {
        if (corners[vid].degree != 2) return corners[vid].degree > 0;
        return is_frame_corner(vid % stride, vid / stride);
    };

    auto get_or_create_junction = [&](int vid) -> int {
        if (vertex_junction[vid] >= 0) return vertex_junction[vid];
        Junction j;
        j.id       = static_cast<int>(map.junctions.size());
        j.grid_pos = {vid % stride, vid / stride};
        j.pos      = {static_cast<double>(j.grid_pos.x), static_cast<double>(j.grid_pos.y)};
        j.on_border =
            (j.grid_pos.x == 0 || j.grid_pos.y == 0 || j.grid_pos.x == w || j.grid_pos.y == h);
        vertex_junction[vid] = j.id;
        map.junctions.push_back(std::move(j));
        return vertex_junction[vid];
    };

    // 3. Extract maximal shared BoundaryChains between junctions (or closed loops)
    for (size_t i = 0; i < edges.size(); i += 2) {
        if (edges[i].chain >= 0) continue;

        int start = static_cast<int>(i);
        // Walk backward to a junction if this is an open chain
        int cur = start;
        while (!is_junction_vertex(edges[cur].from)) {
            const int rev_next = edges[cur ^ 1].next;
            cur                = rev_next ^ 1;
            if (cur == start) break;
        }
        start = cur;

        BoundaryChain chain;
        chain.id         = static_cast<int>(map.chains.size());
        chain.right_face = edges[start].face;
        chain.left_face  = edges[start ^ 1].face;
        chain.on_border  = (chain.left_face < 0 || chain.right_face < 0);

        auto pt_of = [&](int vid) { return cv::Point(vid % stride, vid / stride); };
        chain.grid.push_back(pt_of(edges[start].from));

        cur = start;
        do {
            auto& e = edges[cur];
            if (e.chain >= 0) throw InternalError("boundary chain visited twice");
            e.chain = edges[cur ^ 1].chain = chain.id;
            e.forward                      = true;
            edges[cur ^ 1].forward         = false;
            chain.grid.push_back(pt_of(e.to));
            if (is_junction_vertex(e.to)) break;
            cur = e.next;
        } while (cur != start);

        const int start_vid = edges[start].from;
        const int end_vid   = edges[cur].to;
        if (is_junction_vertex(start_vid)) {
            chain.closed         = false;
            chain.start_junction = get_or_create_junction(start_vid);
            chain.end_junction   = get_or_create_junction(end_vid);
            map.junctions[chain.start_junction].incident.emplace_back(chain.id, false);
            map.junctions[chain.end_junction].incident.emplace_back(chain.id, true);
        } else {
            chain.closed = true;
        }

        // Default samples = grid corners (overwritten by subpixel stage)
        chain.samples.reserve(chain.grid.size());
        for (const auto& g : chain.grid) chain.samples.emplace_back(g.x, g.y);
        map.chains.push_back(std::move(chain));
    }

    // 4. Trace closed face rings from directed half-edges (face >= 0)
    std::vector<uint8_t> visited(edges.size(), 0);
    for (size_t i = 0; i < edges.size(); ++i) {
        if (visited[i] || edges[i].face < 0) continue;
        Ring ring;
        int cur      = static_cast<int>(i);
        double area2 = 0.0;
        do {
            const auto& e   = edges[cur];
            visited[cur]    = 1;
            const double x0 = e.from % stride, y0 = e.from / stride;
            const double x1 = e.to % stride, y1 = e.to / stride;
            area2 += x0 * y1 - x1 * y0;
            if (ring.arcs.empty() || ring.arcs.back().chain != e.chain) {
                ring.arcs.push_back({e.chain, !e.forward});
            }
            cur = e.next;
        } while (cur != static_cast<int>(i));

        if (ring.arcs.size() > 1 && ring.arcs.front().chain == ring.arcs.back().chain) {
            ring.arcs.pop_back();
        }
        ring.signed_area = 0.5 * area2;
        ring.is_hole     = (ring.signed_area < 0.0);
        map.faces[edges[i].face].rings.push_back(std::move(ring));
    }

    // Put outer ring first (largest positive signed area) on every face
    for (auto& f : map.faces) {
        std::sort(f.rings.begin(), f.rings.end(), [](const Ring& a, const Ring& b) {
            if (a.is_hole != b.is_hole) return !a.is_hole;
            return std::abs(a.signed_area) > std::abs(b.signed_area);
        });
    }

    // 5. Exact Topological Containment Tree (parent_face) via hole-barrier BFS
    // Build face adjacency graph (undirected face neighbors + chain ids)
    struct HoleEntry {
        int owner_face;
        int ring_idx;
        double abs_area;
    };

    std::vector<HoleEntry> all_holes;
    for (const auto& f : map.faces) {
        for (size_t ri = 1; ri < f.rings.size(); ++ri) {
            if (f.rings[ri].is_hole)
                all_holes.push_back(
                    {f.id, static_cast<int>(ri), std::abs(f.rings[ri].signed_area)});
        }
    }
    // Process largest holes first so innermost enclosing hole overwrites parent_face last!
    std::sort(all_holes.begin(), all_holes.end(),
              [](const HoleEntry& a, const HoleEntry& b) { return a.abs_area > b.abs_area; });

    std::vector<std::vector<std::pair<int, int>>> face_adj(map.faces.size());
    for (const auto& c : map.chains) {
        if (c.left_face >= 0 && c.right_face >= 0 && c.left_face != c.right_face) {
            face_adj[c.left_face].emplace_back(c.right_face, c.id);
            face_adj[c.right_face].emplace_back(c.left_face, c.id);
        }
    }

    std::vector<int> barrier_mark(map.chains.size(), 0);
    std::vector<int> visit_mark(map.faces.size(), 0);
    int stamp = 0;
    std::vector<int> bfs;

    for (const auto& h_entry : all_holes) {
        ++stamp;
        const auto& ring = map.faces[h_entry.owner_face].rings[h_entry.ring_idx];
        bfs.clear();
        for (const auto& arc : ring.arcs) {
            barrier_mark[arc.chain] = stamp;
            const auto& c           = map.chains[arc.chain];
            const int inner = (c.left_face == h_entry.owner_face) ? c.right_face : c.left_face;
            if (inner >= 0 && inner != h_entry.owner_face && visit_mark[inner] != stamp) {
                visit_mark[inner] = stamp;
                bfs.push_back(inner);
            }
        }
        visit_mark[h_entry.owner_face] = stamp;
        for (size_t bi = 0; bi < bfs.size(); ++bi) {
            const int u              = bfs[bi];
            map.faces[u].parent_face = h_entry.owner_face;
            for (const auto& [v, cid] : face_adj[u]) {
                if (barrier_mark[cid] == stamp || visit_mark[v] == stamp) continue;
                visit_mark[v] = stamp;
                bfs.push_back(v);
            }
        }
    }

    return map;
}

} // namespace

PlanarMap BuildCrackPlanarMap(const ImageData& img, const LabelField& field,
                              const VectorizerConfig& config, TraceMode resolved_mode) {
    auto map = BuildTopologyFromLabelGrid(field.width, field.height, field.labels, field.paints,
                                          config.ignore_background);
    PositionCrackChains(img, field, map, config, resolved_mode);
    return map;
}

PlanarMap BuildSoftPlanarMap(const ImageData& img, const SoftField& soft,
                             const VectorizerConfig& config) {
    auto map = BuildTopologyFromLabelGrid(soft.width, soft.height, soft.dominant, soft.class_paints,
                                          config.ignore_background);
    PositionSoftChains(img, soft, map);
    return map;
}

} // namespace neroued::vectorizer::detail
