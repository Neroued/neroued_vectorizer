#include "icc_utils.h"
#include <neroued/vectorizer/error.h>
#include <neroued/vectorizer/logging.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <vector>

#ifdef NV_HAS_LCMS2
#    include <csetjmp>
#    include <cstdio>
#    include <jpeglib.h>
#    include <lcms2.h>
#endif

namespace neroued::vectorizer::detail {
namespace {
struct Metadata {
    std::vector<uint8_t> icc;
    int orientation = 1;
};

uint32_t Big32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
}

int Orientation(const uint8_t* p, size_t size) {
    if (size >= 6 && std::memcmp(p, "Exif\0\0", 6) == 0) {
        p += 6;
        size -= 6;
    }
    if (size < 8 || !((p[0] == 'I' && p[1] == 'I') || (p[0] == 'M' && p[1] == 'M'))) return 1;
    const bool little = p[0] == 'I';
    auto u16          = [&](size_t at) -> uint32_t {
        if (at > size || size - at < 2) return 0;
        return little ? uint32_t(p[at]) | (uint32_t(p[at + 1]) << 8)
                               : (uint32_t(p[at]) << 8) | p[at + 1];
    };
    auto u32 = [&](size_t at) -> uint32_t {
        if (at > size || size - at < 4) return 0;
        return little ? u16(at) | (u16(at + 2) << 16) : (u16(at) << 16) | u16(at + 2);
    };
    if (u16(2) != 42) return 1;
    const size_t ifd = u32(4);
    if (ifd > size || size - ifd < 2) return 1;
    const size_t count = u16(ifd);
    for (size_t i = 0; i < count; ++i) {
        const size_t at = ifd + 2 + i * 12;
        if (at > size || size - at < 12) break;
        if (u16(at) == 0x0112 && u16(at + 2) == 3 && u32(at + 4) == 1) {
            const int value = static_cast<int>(u16(at + 8));
            return value >= 1 && value <= 8 ? value : 1;
        }
    }
    return 1;
}

Metadata ReadMetadata(const uint8_t* data, size_t size) {
    Metadata metadata;
    if (size >= 2 && data[0] == 0xff && data[1] == 0xd8) {
        size_t position = 2;
        std::map<int, std::vector<uint8_t>> chunks;
        int total    = 0;
        bool invalid = false;
        while (position < size) {
            if (data[position++] != 0xff) break;
            while (position < size && data[position] == 0xff) ++position;
            if (position >= size) break;
            const uint8_t marker = data[position++];
            if (marker == 0xda || marker == 0xd9) break;
            if (marker == 0x01 || (marker >= 0xd0 && marker <= 0xd8)) continue;
            if (size - position < 2) break;
            const size_t length = (size_t(data[position]) << 8) | data[position + 1];
            if (length < 2 || length > size - position) break;
            const uint8_t* payload = data + position + 2;
            const size_t bytes     = length - 2;
            if (marker == 0xe1 && bytes >= 6 && std::memcmp(payload, "Exif\0\0", 6) == 0)
                metadata.orientation = Orientation(payload, bytes);
            if (marker == 0xe2 && bytes >= 14 && std::memcmp(payload, "ICC_PROFILE\0", 12) == 0) {
                const int sequence = payload[12], count = payload[13];
                if (sequence < 1 || count < 1 || sequence > count || (total && total != count) ||
                    chunks.count(sequence))
                    invalid = true;
                total            = count;
                chunks[sequence] = std::vector<uint8_t>(payload + 14, payload + bytes);
            }
            position += length;
        }
        if (invalid || (total && static_cast<int>(chunks.size()) != total))
            throw InputError("incomplete JPEG ICC profile");
        for (const auto& [sequence, chunk] : chunks)
            metadata.icc.insert(metadata.icc.end(), chunk.begin(), chunk.end());
    }
    constexpr std::array<uint8_t, 8> png{{137, 80, 78, 71, 13, 10, 26, 10}};
    if (size >= 8 && std::equal(png.begin(), png.end(), data)) {
        size_t position = 8;
        while (position <= size && size - position >= 12) {
            const size_t length = Big32(data + position);
            if (length > size - position - 12) break;
            const auto* type    = data + position + 4;
            const auto* payload = data + position + 8;
            if (std::memcmp(type, "eXIf", 4) == 0)
                metadata.orientation = Orientation(payload, length);
            if (std::memcmp(type, "iCCP", 4) == 0) {
                size_t name = 0;
                while (name < length && payload[name]) ++name;
                if (name + 2 >= length || payload[name + 1] != 0)
                    throw InputError("invalid PNG ICC profile header");
                size_t capacity = 16384;
                int status      = Z_BUF_ERROR;
                while (status == Z_BUF_ERROR && capacity <= 64 * 1024 * 1024) {
                    metadata.icc.resize(capacity);
                    uLongf output = static_cast<uLongf>(capacity);
                    status        = uncompress(metadata.icc.data(), &output, payload + name + 2,
                                               static_cast<uLong>(length - name - 2));
                    if (status == Z_OK) metadata.icc.resize(output);
                    capacity *= 2;
                }
                if (status != Z_OK) throw InputError("invalid or oversized PNG ICC profile");
            }
            if (std::memcmp(type, "IEND", 4) == 0) break;
            position += length + 12;
        }
    }
    return metadata;
}

cv::Mat Orient(cv::Mat image, int orientation) {
    cv::Mat transformed;
    switch (orientation) {
    case 2:
        cv::flip(image, transformed, 1);
        break;
    case 3:
        cv::rotate(image, transformed, cv::ROTATE_180);
        break;
    case 4:
        cv::flip(image, transformed, 0);
        break;
    case 5:
        cv::transpose(image, transformed);
        break;
    case 6:
        cv::rotate(image, transformed, cv::ROTATE_90_CLOCKWISE);
        break;
    case 7:
        cv::transpose(image, transformed);
        cv::flip(transformed, transformed, -1);
        break;
    case 8:
        cv::rotate(image, transformed, cv::ROTATE_90_COUNTERCLOCKWISE);
        break;
    default:
        return image;
    }
    return transformed;
}
#ifdef NV_HAS_LCMS2
struct ProfileDeleter {
    void operator()(void* p) const {
        if (p) cmsCloseProfile(p);
    }
};

struct TransformDeleter {
    void operator()(void* p) const {
        if (p) cmsDeleteTransform(p);
    }
};

using Profile   = std::unique_ptr<void, ProfileDeleter>;
using Transform = std::unique_ptr<void, TransformDeleter>;

struct JpegError {
    jpeg_error_mgr base;
    std::jmp_buf jump;
};

struct JpegContext {
    jpeg_decompress_struct decoder{};
    JpegError error{};
    cv::Mat pixels;
};

void JpegFailure(j_common_ptr info) {
    auto* error = reinterpret_cast<JpegError*>(info->err);
    std::longjmp(error->jump, 1);
}

cv::Mat DecodeCmyk(const uint8_t* data, size_t size) {
    // All objects with destructors live before setjmp; error recovery does not jump over them.
    auto context                   = std::make_unique<JpegContext>();
    auto* decoder                  = &context->decoder;
    decoder->err                   = jpeg_std_error(&context->error.base);
    context->error.base.error_exit = JpegFailure;
    if (setjmp(context->error.jump)) {
        jpeg_destroy_decompress(decoder);
        return {};
    }
    jpeg_create_decompress(decoder);
    jpeg_mem_src(decoder, data, static_cast<unsigned long>(size));
    jpeg_read_header(decoder, TRUE);
    if (decoder->jpeg_color_space != JCS_CMYK && decoder->jpeg_color_space != JCS_YCCK) {
        jpeg_destroy_decompress(decoder);
        return {};
    }
    decoder->out_color_space = JCS_CMYK;
    jpeg_start_decompress(decoder);
    context->pixels.create(static_cast<int>(decoder->output_height),
                           static_cast<int>(decoder->output_width), CV_8UC4);
    while (decoder->output_scanline < decoder->output_height) {
        auto* row = context->pixels.ptr<uint8_t>(static_cast<int>(decoder->output_scanline));
        jpeg_read_scanlines(decoder, &row, 1);
    }
    const bool inverted = decoder->saw_Adobe_marker;
    jpeg_finish_decompress(decoder);
    jpeg_destroy_decompress(decoder);
    if (inverted) cv::bitwise_not(context->pixels, context->pixels);
    return context->pixels;
}

cv::Mat ApplyProfile(const cv::Mat& decoded, const std::vector<uint8_t>& icc,
                     const uint8_t* encoded, size_t size) {
    Profile source(cmsOpenProfileFromMem(icc.data(), static_cast<cmsUInt32Number>(icc.size())));
    Profile destination(cmsCreate_sRGBProfile());
    if (!source || !destination) throw InputError("invalid ICC profile");
    const auto space = cmsGetColorSpace(source.get());
    cv::Mat input, alpha;
    cmsUInt32Number source_type = 0;
    const bool sixteen          = decoded.depth() == CV_16U;
    if (space == cmsSigCmykData) {
        input = DecodeCmyk(encoded, size);
        if (input.empty()) throw InputError("CMYK profile requires a CMYK JPEG image");
        source_type = TYPE_CMYK_8;
    } else {
        if (decoded.channels() == 4) {
            cv::extractChannel(decoded, alpha, 3);
            cv::cvtColor(decoded, input, cv::COLOR_BGRA2BGR);
        } else
            input = decoded;
        if (space == cmsSigRgbData) {
            if (input.channels() == 1) cv::cvtColor(input, input, cv::COLOR_GRAY2BGR);
            source_type = sixteen ? TYPE_BGR_16 : TYPE_BGR_8;
        } else if (space == cmsSigGrayData) {
            if (input.channels() != 1) cv::cvtColor(input, input, cv::COLOR_BGR2GRAY);
            source_type = sixteen ? TYPE_GRAY_16 : TYPE_GRAY_8;
        } else
            throw InputError("unsupported ICC color space");
    }
    const bool output16 = input.depth() == CV_16U;
    Transform transform(cmsCreateTransform(
        source.get(), source_type, destination.get(), output16 ? TYPE_BGR_16 : TYPE_BGR_8,
        INTENT_RELATIVE_COLORIMETRIC, cmsFLAGS_BLACKPOINTCOMPENSATION));
    if (!transform) throw InputError("cannot construct ICC to sRGB transform");
    cv::Mat result(input.size(), output16 ? CV_16UC3 : CV_8UC3);
    for (int y = 0; y < input.rows; ++y)
        cmsDoTransform(transform.get(), input.ptr(y), result.ptr(y),
                       static_cast<cmsUInt32Number>(input.cols));
    if (!alpha.empty()) {
        cv::cvtColor(result, result, cv::COLOR_BGR2BGRA);
        cv::insertChannel(alpha, result, 3);
    }
    return result;
}
#endif
/// Minimal, zero-dependency GIF87a/GIF89a first-frame decoder (BGRA with transparency support).
cv::Mat DecodeGifFirstFrame(const uint8_t* data, size_t size) {
    if (size < 13) return {};
    if (std::memcmp(data, "GIF87a", 6) != 0 && std::memcmp(data, "GIF89a", 6) != 0) return {};

    auto rd16 = [&](size_t off) -> uint16_t {
        return static_cast<uint16_t>(data[off]) | (static_cast<uint16_t>(data[off + 1]) << 8);
    };

    const int screen_w = rd16(6);
    const int screen_h = rd16(8);
    if (screen_w <= 0 || screen_h <= 0 ||
        static_cast<int64_t>(screen_w) * screen_h > 64LL * 1024 * 1024)
        return {};

    const uint8_t g_packed = data[10];
    const bool has_gct     = (g_packed & 0x80) != 0;
    const int gct_size     = has_gct ? (1 << ((g_packed & 0x07) + 1)) : 0;
    size_t pos             = 13;

    std::vector<cv::Vec3b> gct;
    if (has_gct) {
        if (pos + static_cast<size_t>(gct_size) * 3 > size) return {};
        gct.resize(static_cast<size_t>(gct_size));
        for (int i = 0; i < gct_size; ++i) {
            gct[static_cast<size_t>(i)] = {data[pos + 2], data[pos + 1], data[pos]}; // BGR
            pos += 3;
        }
    }

    bool has_trans  = false;
    int trans_index = -1;

    auto skip_subblocks = [&]() -> bool {
        while (pos < size) {
            const uint8_t len = data[pos++];
            if (len == 0) return true;
            if (pos + len > size) return false;
            pos += len;
        }
        return false;
    };

    while (pos < size) {
        const uint8_t intro = data[pos++];
        if (intro == 0x3B) break; // Trailer
        if (intro == 0x21) {      // Extension
            if (pos >= size) return {};
            const uint8_t label = data[pos++];
            if (label == 0xF9 && pos + 5 <= size && data[pos] == 4) {
                const uint8_t flags = data[pos + 1];
                has_trans           = (flags & 0x01) != 0;
                trans_index         = data[pos + 4];
                pos += 5;
                if (pos < size && data[pos] == 0) ++pos;
            } else {
                if (!skip_subblocks()) return {};
            }
            continue;
        }
        if (intro != 0x2C) continue; // Wait for Image Descriptor

        if (pos + 9 > size) return {};
        const int left         = rd16(pos);
        const int top          = rd16(pos + 2);
        const int iw           = rd16(pos + 4);
        const int ih           = rd16(pos + 6);
        const uint8_t i_packed = data[pos + 8];
        pos += 9;

        const bool has_lct    = (i_packed & 0x80) != 0;
        const bool interlaced = (i_packed & 0x40) != 0;
        const int lct_size    = has_lct ? (1 << ((i_packed & 0x07) + 1)) : 0;

        std::vector<cv::Vec3b> lct;
        if (has_lct) {
            if (pos + static_cast<size_t>(lct_size) * 3 > size) return {};
            lct.resize(static_cast<size_t>(lct_size));
            for (int i = 0; i < lct_size; ++i) {
                lct[static_cast<size_t>(i)] = {data[pos + 2], data[pos + 1], data[pos]};
                pos += 3;
            }
        }
        const auto& palette = has_lct ? lct : gct;
        if (palette.empty() || iw <= 0 || ih <= 0) return {};

        if (pos >= size) return {};
        const int min_code_size = data[pos++];
        if (min_code_size < 2 || min_code_size > 11) return {};

        // Gather LZW sub-block stream
        std::vector<uint8_t> stream;
        while (pos < size) {
            const uint8_t len = data[pos++];
            if (len == 0) break;
            if (pos + len > size) return {};
            stream.insert(stream.end(), data + pos, data + pos + len);
            pos += len;
        }

        // LZW decode
        const int clear_code = 1 << min_code_size;
        const int eoi_code   = clear_code + 1;
        int code_size        = min_code_size + 1;
        int next_code        = eoi_code + 1;

        std::array<int, 4096> prefix{};
        std::array<uint8_t, 4096> suffix{};
        for (int i = 0; i < clear_code; ++i) {
            prefix[i] = -1;
            suffix[i] = static_cast<uint8_t>(i);
        }

        std::vector<uint8_t> indices;
        indices.reserve(static_cast<size_t>(iw) * ih);
        std::vector<uint8_t> stack;
        stack.reserve(4096);

        size_t bit_pos          = 0;
        const size_t total_bits = stream.size() * 8;
        auto read_code          = [&]() -> int {
            if (bit_pos + static_cast<size_t>(code_size) > total_bits) return -1;
            uint32_t val = 0;
            for (int b = 0; b < code_size; ++b) {
                const size_t bp = bit_pos + static_cast<size_t>(b);
                val |= static_cast<uint32_t>((stream[bp >> 3] >> (bp & 7)) & 1u) << b;
            }
            bit_pos += static_cast<size_t>(code_size);
            return static_cast<int>(val);
        };

        int prev_code       = -1;
        uint8_t first_char  = 0;
        const size_t max_px = static_cast<size_t>(iw) * ih;
        while (indices.size() < max_px) {
            const int code = read_code();
            if (code < 0 || code == eoi_code) break;
            if (code == clear_code) {
                code_size = min_code_size + 1;
                next_code = eoi_code + 1;
                prev_code = -1;
                continue;
            }
            int cur = code;
            stack.clear();
            if (cur >= next_code) {
                if (prev_code < 0 || cur > next_code) break;
                stack.push_back(first_char);
                cur = prev_code;
            }
            while (cur >= clear_code && cur < 4096 && stack.size() < 4096) {
                stack.push_back(suffix[cur]);
                cur = prefix[cur];
            }
            if (cur < 0 || cur >= 4096) break;
            first_char = suffix[cur];
            stack.push_back(first_char);

            for (size_t k = stack.size(); k-- > 0 && indices.size() < max_px;)
                indices.push_back(stack[k]);

            if (prev_code >= 0 && next_code < 4096) {
                prefix[next_code] = prev_code;
                suffix[next_code] = first_char;
                ++next_code;
                if (next_code == (1 << code_size) && code_size < 12) ++code_size;
            }
            prev_code = code;
        }

        // Blit decoded indices onto full logical screen
        cv::Mat out(screen_h, screen_w, CV_8UC4, cv::Scalar(0, 0, 0, 0));
        auto put_row = [&](int src_row, int dst_y) {
            if (dst_y < 0 || dst_y >= screen_h) return;
            auto* row = out.ptr<cv::Vec4b>(dst_y);
            for (int x = 0; x < iw; ++x) {
                const size_t si = static_cast<size_t>(src_row) * iw + x;
                if (si >= indices.size()) return;
                const int dx = left + x;
                if (dx < 0 || dx >= screen_w) continue;
                const int idx = indices[si];
                if (has_trans && idx == trans_index) {
                    row[dx] = {0, 0, 0, 0};
                } else if (idx < static_cast<int>(palette.size())) {
                    const auto& c = palette[static_cast<size_t>(idx)];
                    row[dx]       = {c[0], c[1], c[2], 255};
                }
            }
        };

        if (!interlaced) {
            for (int y = 0; y < ih; ++y) put_row(y, top + y);
        } else {
            constexpr std::array<int, 4> kStart{0, 4, 2, 1};
            constexpr std::array<int, 4> kStep{8, 8, 4, 2};
            int src_y = 0;
            for (int pass = 0; pass < 4; ++pass) {
                for (int y = kStart[pass]; y < ih && src_y < ih; y += kStep[pass], ++src_y)
                    put_row(src_y, top + y);
            }
        }
        return out;
    }
    return {};
}

} // namespace

cv::Mat LoadImageIcc(const uint8_t* data, size_t size) {
    if (!data || size == 0) throw InputError("empty image buffer");
    if (size > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw InputError("encoded image exceeds decoder size limit");

    // Fast path for GIF87a/GIF89a (OpenCV imdecode does not ship GIF decoding on many platforms)
    if (size >= 6 && (std::memcmp(data, "GIF87a", 6) == 0 || std::memcmp(data, "GIF89a", 6) == 0)) {
        cv::Mat gif = DecodeGifFirstFrame(data, size);
        if (gif.empty()) throw InputError("failed to decode GIF image buffer");
        return gif;
    }

    Metadata metadata;
    try {
        metadata = ReadMetadata(data, size);
    } catch (const InputError& e) {
        spdlog::warn("ignoring malformed image ICC/EXIF metadata: {}", e.what());
    }

    cv::Mat image =
        cv::imdecode(cv::Mat(1, static_cast<int>(size), CV_8UC1, const_cast<uint8_t*>(data)),
                     cv::IMREAD_UNCHANGED);
    if (image.empty()) throw InputError("failed to decode image buffer");
    if (!metadata.icc.empty()) {
#ifdef NV_HAS_LCMS2
        try {
            image = ApplyProfile(image, metadata.icc, data, size);
        } catch (const InputError& e) {
            spdlog::warn("ignoring invalid/unsupported ICC profile (falling back to sRGB): {}",
                         e.what());
        }
#else
        throw InputError("this image has an ICC profile; rebuild with lcms2 and libjpeg support");
#endif
    }
    return Orient(std::move(image), metadata.orientation);
}

cv::Mat LoadImageIcc(const std::string& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw IOError("cannot open image: " + path);
    const auto length = input.tellg();
    if (length <= 0 || length > std::numeric_limits<int>::max())
        throw InputError("invalid encoded image size");
    std::vector<uint8_t> bytes(static_cast<size_t>(length));
    input.seekg(0);
    if (!input.read(reinterpret_cast<char*>(bytes.data()), length))
        throw IOError("failed to read image: " + path);
    return LoadImageIcc(bytes.data(), bytes.size());
}
} // namespace neroued::vectorizer::detail
