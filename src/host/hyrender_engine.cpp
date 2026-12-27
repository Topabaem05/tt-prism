#include "hyrender/hyrender_engine.hpp"

#include "hyrender/gbuffer_contract.hpp"
#include "hyrender/l1_memory_map.hpp"
#include "hyrender/weight_packer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace hyrender {

namespace {

[[nodiscard]] inline float silu_stable(float value) noexcept {
    // v / (1 + exp(-v)), with the negative branch rewritten to keep exp bounded.
    if (value >= 0.0f) {
        return value / (1.0f + std::exp(-value));
    }
    const float e = std::exp(value);
    return (value * e) / (1.0f + e);
}

[[nodiscard]] uint32_t clamp_to_u32(std::int64_t value, uint32_t upper) noexcept {
    if (value < 0) {
        return 0u;
    }
    if (static_cast<uint64_t>(value) >= static_cast<uint64_t>(upper)) {
        return upper == 0u ? 0u : upper - 1u;
    }
    return static_cast<uint32_t>(value);
}

} // namespace

struct HyRenderEngine::Impl {
    RenderProfile profile{};
    L1MemoryMap l1_map{};
    ExecutionBackend backend = ExecutionBackend::Reference;
    int device_id = 0;
    bool weights_loaded = false;
    uint64_t frames_rendered = 0;

    uint32_t width = 0;
    uint32_t height = 0;
    size_t input_bytes = 0;
    size_t output_words = 0;
    size_t hidden_words = 0;

    // Unpacked model weights in the layouts used by the reference math.
    // Projection: tile 0 [out=16][in=16].
    std::array<std::array<float, 16>, 16> w_proj{};
    // Convolution: tiles 1+2 [out=8][in=16][tap=9], stored [oc][tap][ic]
    // for contiguous input-channel accumulation in the local halo layout.
    std::array<std::array<std::array<float, 16>, 9>, 8> w_conv{};
    // Output head: tile 2 offset 128 [out=12][in=8].
    std::array<std::array<float, 8>, 12> w_out{};
};

RenderProfile profile_sim_micro() noexcept {
    return RenderProfile{4u, 4u, 64u, 64u, 32u, 6u};
}

RenderProfile profile_wormhole_n150() noexcept {
    return RenderProfile{8u, 8u, 160u, 96u, 32u, 6u};
}

RenderProfile profile_blackhole_p150() noexcept {
    return RenderProfile{12u, 9u, 160u, 128u, 32u, 6u,
                         static_cast<uint32_t>(kL1CbBudgetBytes),
                         static_cast<uint32_t>(kBlackholeL1Bytes)};
}

RenderProfile profile_blackhole_p150_full120() noexcept {
    return RenderProfile{10u, 12u, 192u, 96u, 32u, 6u,
                         1500u * 1024u,
                         static_cast<uint32_t>(kBlackholeL1Bytes)};
}

HyRenderEngine::HyRenderEngine(const RenderProfile& profile,
                               int device_id,
                               ExecutionBackend backend) {
    if (backend == ExecutionBackend::TT_Metal) {
        throw std::runtime_error(
            "TT-Metal backend is not available in this build; use "
            "ExecutionBackend::Reference");
    }
    if (backend != ExecutionBackend::Reference) {
        throw std::invalid_argument("HyRenderEngine: unknown execution backend");
    }

    const L1MemoryMap l1_map = make_l1_memory_map(
        profile.grid_x, profile.grid_y, profile.core_w, profile.core_h,
        profile.strip_h, profile.num_conv_layers);
    const LayoutValidation validation = validate_l1_layout(
        l1_map, profile.l1_budget_bytes, profile.l1_capacity_bytes);
    if (!validation.ok) {
        std::string message = "HyRenderEngine: invalid render profile:";
        for (const std::string& error : validation.errors) {
            message += " [" + error + "]";
        }
        throw std::invalid_argument(message);
    }

    const uint64_t width64 =
        static_cast<uint64_t>(profile.grid_x) * static_cast<uint64_t>(profile.core_w);
    const uint64_t height64 =
        static_cast<uint64_t>(profile.grid_y) * static_cast<uint64_t>(profile.core_h);
    if (width64 == 0u || height64 == 0u ||
        width64 > std::numeric_limits<uint32_t>::max() ||
        height64 > std::numeric_limits<uint32_t>::max() ||
        width64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / 2u) ||
        height64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / 2u)) {
        throw std::invalid_argument("HyRenderEngine: profile dimensions overflow");
    }

    const uint64_t pixels = width64 * height64;
    if (pixels == 0u ||
        pixels > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / 32u)) {
        throw std::invalid_argument("HyRenderEngine: profile pixel count overflow");
    }
    const size_t input_bytes = static_cast<size_t>(pixels) * kGBufferStickBytes;
    const size_t output_words =
        static_cast<size_t>(pixels) * kOutputWordsPerInputPixel;
    const size_t hidden_words = static_cast<size_t>(pixels) * kHiddenChannels;
    if (input_bytes / kGBufferStickBytes != static_cast<size_t>(pixels) ||
        output_words / kOutputWordsPerInputPixel != static_cast<size_t>(pixels) ||
        hidden_words / kHiddenChannels != static_cast<size_t>(pixels)) {
        throw std::invalid_argument("HyRenderEngine: profile buffer size overflow");
    }

    auto impl = std::make_unique<Impl>();
    impl->profile = profile;
    impl->l1_map = l1_map;
    impl->backend = backend;
    impl->device_id = device_id;
    impl->width = static_cast<uint32_t>(width64);
    impl->height = static_cast<uint32_t>(height64);
    impl->input_bytes = input_bytes;
    impl->output_words = output_words;
    impl->hidden_words = hidden_words;
    impl_ = std::move(impl);
}

HyRenderEngine::~HyRenderEngine() = default;
HyRenderEngine::HyRenderEngine(HyRenderEngine&&) noexcept = default;
HyRenderEngine& HyRenderEngine::operator=(HyRenderEngine&&) noexcept = default;

void HyRenderEngine::upload_weights_bfp8(std::span<const uint8_t> packed_bfp8_tiles) {
    if (!impl_) {
        throw std::runtime_error("upload_weights_bfp8 on moved-from HyRenderEngine");
    }
    constexpr size_t kExpectedBytes =
        static_cast<size_t>(kReferenceModelTiles) * kBfp8TileBytes;
    if (packed_bfp8_tiles.size() != kExpectedBytes) {
        throw std::invalid_argument(
            "upload_weights_bfp8: expected " + std::to_string(kExpectedBytes) +
            " bytes, got " + std::to_string(packed_bfp8_tiles.size()));
    }

    const std::vector<float> unpacked =
        unpack_bfp8_b_tiles(packed_bfp8_tiles, kReferenceModelTiles);

    std::array<std::array<float, 16>, 16> proj{};
    std::array<std::array<std::array<float, 16>, 9>, 8> conv{};
    std::array<std::array<float, 8>, 12> out{};

    // Tile 0: projection matrix [out=16][in=16], index o*16+i.
    constexpr size_t kTile0Base = 0u;
    for (uint32_t o = 0; o < 16u; ++o) {
        for (uint32_t i = 0; i < 16u; ++i) {
            proj[o][i] = unpacked[kTile0Base + static_cast<size_t>(o) * 16u + i];
        }
    }

    // Tiles 1+2: convolution [out=8][in=16][tap=9].
    // Generated weight index is (oc*16+ic)*9+tap starting at tile 1 base.
    constexpr size_t kConvBase = static_cast<size_t>(1u) * kBfp8TileElements;
    for (uint32_t oc = 0; oc < 8u; ++oc) {
        for (uint32_t ic = 0; ic < 16u; ++ic) {
            for (uint32_t tap = 0; tap < 9u; ++tap) {
                const size_t conv_index =
                    (static_cast<size_t>(oc) * 16u + ic) * 9u + tap;
                conv[oc][tap][ic] = unpacked[kConvBase + conv_index];
            }
        }
    }

    // Tile 2 offset 128: output head [out=12][in=8], index o*8+i.
    constexpr size_t kOutBase =
        static_cast<size_t>(2u) * kBfp8TileElements + 128u;
    for (uint32_t o = 0; o < 12u; ++o) {
        for (uint32_t i = 0; i < 8u; ++i) {
            out[o][i] = unpacked[kOutBase + static_cast<size_t>(o) * 8u + i];
        }
    }

    impl_->w_proj = proj;
    impl_->w_conv = conv;
    impl_->w_out = out;
    impl_->weights_loaded = true;
}

void HyRenderEngine::render_frame(std::span<const uint8_t> host_gbuffer_sticks_32b,
                                  std::span<uint32_t> host_out_rgb_r11g11b10,
                                  std::span<uint16_t> host_out_hidden_fp16) {
    if (!impl_) {
        throw std::runtime_error("render_frame on moved-from HyRenderEngine");
    }
    Impl& im = *impl_;
    if (!im.weights_loaded) {
        throw std::runtime_error(
            "render_frame called before upload_weights_bfp8");
    }
    if (host_gbuffer_sticks_32b.size() != im.input_bytes) {
        throw std::invalid_argument(
            "render_frame: input size mismatch: expected " +
            std::to_string(im.input_bytes) + " bytes, got " +
            std::to_string(host_gbuffer_sticks_32b.size()));
    }
    if (host_out_rgb_r11g11b10.size() != im.output_words) {
        throw std::invalid_argument(
            "render_frame: output RGB size mismatch: expected " +
            std::to_string(im.output_words) + " words, got " +
            std::to_string(host_out_rgb_r11g11b10.size()));
    }
    if (host_out_hidden_fp16.size() != im.hidden_words) {
        throw std::invalid_argument(
            "render_frame: output hidden size mismatch: expected " +
            std::to_string(im.hidden_words) + " words, got " +
            std::to_string(host_out_hidden_fp16.size()));
    }

    const uint32_t width = im.width;
    const uint32_t height = im.height;
    const size_t pixel_count = static_cast<size_t>(width) * height;
    const RenderProfile& profile = im.profile;

    // Per-pixel projection and light gate, row-major input pixel order.
    std::vector<float> projection(pixel_count * 16u);
    std::vector<float> gates(pixel_count);
    for (size_t pixel = 0; pixel < pixel_count; ++pixel) {
        PackedPixelStick stick{};
        std::memcpy(&stick,
                    host_gbuffer_sticks_32b.data() + pixel * kGBufferStickBytes,
                    sizeof(PackedPixelStick));

        float x[16];
        x[0] = half_bits_to_float(stick.oct_normal_xy[0]);
        x[1] = half_bits_to_float(stick.oct_normal_xy[1]);
        x[2] = half_bits_to_float(stick.log_depth);
        x[3] = half_bits_to_float(stick.roughness_edge_prior);
        x[4] = static_cast<float>(stick.mat_id) / 65535.0f;
        x[5] = static_cast<float>(stick.uv_packed) / 65535.0f;
        x[6] = half_bits_to_float(stick.light_dir_env_code[0]);
        x[7] = half_bits_to_float(stick.light_dir_env_code[1]);
        for (uint32_t c = 0; c < kHiddenChannels; ++c) {
            x[8u + c] = half_bits_to_float(stick.warped_prev_hidden[c]);
        }

        const float light_x = x[6];
        const float light_y = x[7];
        float gate = 0.0f;
        if (!(light_x == 0.0f && light_y == 0.0f)) {
            const float light_mag = std::sqrt(light_x * light_x + light_y * light_y);
            gate = std::clamp(1.5f * light_mag, 0.0f, 1.0f);
        }
        gates[pixel] = gate;

        float* proj = projection.data() + pixel * 16u;
        for (uint32_t i = 0; i < 16u; ++i) {
            float acc = 0.0f;
            for (uint32_t j = 0; j < 16u; ++j) {
                acc += im.w_proj[i][j] * x[j];
            }
            proj[i] = silu_stable(acc);
        }
    }

    // Fixed core order (cy, cx) with a local padded halo. The halo pulls
    // already-projected neighbouring pixels and clamp-to-edge at grid borders.
    const uint32_t core_w = profile.core_w;
    const uint32_t core_h = profile.core_h;
    const uint32_t halo_w = core_w + 2u;
    const uint32_t halo_h = core_h + 2u;
    const size_t halo_stride = static_cast<size_t>(halo_w) * 16u;
    std::vector<float> halo(static_cast<size_t>(halo_h) * halo_stride);

    const size_t out_w = static_cast<size_t>(width) * kUpscaleFactor;
    uint32_t* const out_rgb = host_out_rgb_r11g11b10.data();
    uint16_t* const out_hidden = host_out_hidden_fp16.data();

    for (uint32_t cy = 0; cy < profile.grid_y; ++cy) {
        const uint32_t y0 = cy * core_h;
        for (uint32_t cx = 0; cx < profile.grid_x; ++cx) {
            const uint32_t x0 = cx * core_w;

            for (uint32_t hy = 0; hy < halo_h; ++hy) {
                const uint32_t gy = clamp_to_u32(
                    static_cast<std::int64_t>(y0) +
                        static_cast<std::int64_t>(hy) - 1,
                    height);
                for (uint32_t hx = 0; hx < halo_w; ++hx) {
                    const uint32_t gx = clamp_to_u32(
                        static_cast<std::int64_t>(x0) +
                            static_cast<std::int64_t>(hx) - 1,
                        width);
                    const float* src =
                        projection.data() +
                        (static_cast<size_t>(gy) * width + gx) * 16u;
                    float* dst =
                        halo.data() + static_cast<size_t>(hy) * halo_stride +
                        static_cast<size_t>(hx) * 16u;
                    std::memcpy(dst, src, 16u * sizeof(float));
                }
            }

            for (uint32_t ly = 0; ly < core_h; ++ly) {
                const uint32_t py = y0 + ly;
                for (uint32_t lx = 0; lx < core_w; ++lx) {
                    const uint32_t px = x0 + lx;

                    float h[kHiddenChannels];
                    for (uint32_t oc = 0; oc < 8u; ++oc) {
                        float acc = 0.0f;
                        for (uint32_t tap = 0; tap < 9u; ++tap) {
                            const uint32_t dy = tap / 3u;
                            const uint32_t dx = tap % 3u;
                            const float* p =
                                halo.data() +
                                (static_cast<size_t>(ly + dy) * halo_w +
                                 (lx + dx)) *
                                    16u;
                            const float* wc = im.w_conv[oc][tap].data();
                            for (uint32_t ic = 0; ic < 16u; ++ic) {
                                acc += wc[ic] * p[ic];
                            }
                        }
                        h[oc] = silu_stable(acc);
                    }

                    uint16_t* hidden =
                        out_hidden + (static_cast<size_t>(py) * width + px) *
                                          kHiddenChannels;
                    for (uint32_t oc = 0; oc < kHiddenChannels; ++oc) {
                        hidden[oc] = float_to_half_bits(h[oc]);
                    }

                    float out_channels[12];
                    for (uint32_t oc = 0; oc < 12u; ++oc) {
                        float acc = 0.0f;
                        for (uint32_t ic = 0; ic < kHiddenChannels; ++ic) {
                            acc += im.w_out[oc][ic] * h[ic];
                        }
                        out_channels[oc] = acc;
                    }

                    const float gate =
                        gates[static_cast<size_t>(py) * width + px];
                    uint32_t packed[4];
                    for (uint32_t s = 0; s < 4u; ++s) {
                        const float r =
                            std::clamp(out_channels[3u * s + 0u], 0.0f, 1.0f) * gate;
                        const float g =
                            std::clamp(out_channels[3u * s + 1u], 0.0f, 1.0f) * gate;
                        const float b =
                            std::clamp(out_channels[3u * s + 2u], 0.0f, 1.0f) * gate;
                        packed[s] = pack_r11g11b10(r, g, b);
                    }

                    // PixelShuffle: s=0 TL, 1 TR, 2 BL, 3 BR.
                    const size_t out_y = static_cast<size_t>(py) * kUpscaleFactor;
                    const size_t out_x = static_cast<size_t>(px) * kUpscaleFactor;
                    out_rgb[out_y * out_w + out_x] = packed[0];
                    out_rgb[out_y * out_w + out_x + 1u] = packed[1];
                    out_rgb[(out_y + 1u) * out_w + out_x] = packed[2];
                    out_rgb[(out_y + 1u) * out_w + out_x + 1u] = packed[3];
                }
            }
        }
    }

    ++im.frames_rendered;
}

size_t HyRenderEngine::total_l1_cb_bytes_per_core() const noexcept {
    return impl_ ? static_cast<size_t>(impl_->l1_map.total_cb_bytes) : 0u;
}

const RenderProfile& HyRenderEngine::profile() const noexcept {
    static const RenderProfile kEmpty{};
    return impl_ ? impl_->profile : kEmpty;
}

size_t HyRenderEngine::required_input_bytes() const noexcept {
    return impl_ ? impl_->input_bytes : 0u;
}

size_t HyRenderEngine::required_output_words() const noexcept {
    return impl_ ? impl_->output_words : 0u;
}

size_t HyRenderEngine::required_hidden_words() const noexcept {
    return impl_ ? impl_->hidden_words : 0u;
}

uint64_t HyRenderEngine::frames_rendered() const noexcept {
    return impl_ ? impl_->frames_rendered : 0u;
}

} // namespace hyrender
