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

[[nodiscard]] inline float temporal_bilinear_component(const float* image,
                                                      uint32_t width,
                                                      uint32_t height,
                                                      uint32_t channels,
                                                      size_t channel,
                                                      float sx,
                                                      float sy) noexcept {
    const int32_t x0 = static_cast<int32_t>(std::floor(sx));
    const int32_t y0 = static_cast<int32_t>(std::floor(sy));
    const float fx = sx - static_cast<float>(x0);
    const float fy = sy - static_cast<float>(y0);
    const int32_t x0c = std::clamp(x0, 0, static_cast<int32_t>(width) - 1);
    const int32_t x1c = std::clamp(x0 + 1, 0, static_cast<int32_t>(width) - 1);
    const int32_t y0c = std::clamp(y0, 0, static_cast<int32_t>(height) - 1);
    const int32_t y1c = std::clamp(y0 + 1, 0, static_cast<int32_t>(height) - 1);
    const size_t row0 = static_cast<size_t>(y0c) * width;
    const size_t row1 = static_cast<size_t>(y1c) * width;
    const size_t i00 = (row0 + static_cast<size_t>(x0c)) * channels + channel;
    const size_t i01 = (row0 + static_cast<size_t>(x1c)) * channels + channel;
    const size_t i10 = (row1 + static_cast<size_t>(x0c)) * channels + channel;
    const size_t i11 = (row1 + static_cast<size_t>(x1c)) * channels + channel;
    const float top = image[i00] * (1.0f - fx) + image[i01] * fx;
    const float bottom = image[i10] * (1.0f - fx) + image[i11] * fx;
    return top * (1.0f - fy) + bottom * fy;
}

} // namespace

struct HyRenderEngine::Impl {
    RenderProfile profile{};
    L1MemoryMap l1_map{};
    ExecutionBackend backend = ExecutionBackend::Reference;
    int device_id = 0;
    bool weights_loaded = false;
    uint64_t frames_rendered = 0;
    bool has_previous_frame = false;

    uint32_t width = 0;
    uint32_t height = 0;
    size_t input_bytes = 0;
    size_t aux_bytes = 0;
    size_t output_words = 0;
    size_t hidden_words = 0;

    // Previous-frame decoded state for render_frame_3d (temporal SR).
    // RGB lives at 2x output resolution, hidden at 1x input resolution.
    std::vector<float> prev_rgb;
    std::vector<float> prev_hidden;

    // Unpacked model weights in the layouts used by the reference math.
    // Projection: tile 0 [out=16][in=16].
    std::array<std::array<float, 16>, 16> w_proj{};
    // Convolution: tiles 1+2 [out=8][in=16][tap=9], stored [oc][tap][ic]
    // for contiguous input-channel accumulation in the local halo layout.
    std::array<std::array<std::array<float, 16>, 9>, 8> w_conv{};
    // Output head: tile 2 offset 128 [out=12][in=8].
    std::array<std::array<float, 8>, 12> w_out{};

    // Full 168-tile model support (kept alongside the legacy 3-tile path).
    bool full_model = false;
    std::array<float, 32u * 32u> f_stage0{};
    std::array<std::array<std::array<float, 32u * 32u>, 9u>, 4u> f_rep{};
    std::array<float, 32u * 32u> f_s5_cur{};
    std::array<float, 32u * 32u> f_s5_hist{};
    std::array<std::array<float, 32u * 32u>, 4u> f_rgb{};
    std::array<std::array<float, 32u * 32u>, 4u> f_hidden{};

    void shade_reference(std::span<const uint8_t> host_gbuffer_sticks_32b,
                         std::span<uint32_t> host_out_rgb_r11g11b10,
                         std::span<uint16_t> host_out_hidden_fp16) const;
    void shade_reference_full168(std::span<const uint8_t> host_shade32,
                                 std::span<const uint8_t> host_aux16,
                                 std::span<uint32_t> host_out_rgb_r11g11b10,
                                 std::span<uint16_t> host_out_hidden_fp16) const;
};

void HyRenderEngine::Impl::shade_reference(
    std::span<const uint8_t> host_gbuffer_sticks_32b,
    std::span<uint32_t> host_out_rgb_r11g11b10,
    std::span<uint16_t> host_out_hidden_fp16) const {
    const uint32_t width = this->width;
    const uint32_t height = this->height;
    const size_t pixel_count = static_cast<size_t>(width) * height;
    const RenderProfile& profile = this->profile;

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
                acc += w_proj[i][j] * x[j];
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
                            const float* wc = w_conv[oc][tap].data();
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
                            acc += w_out[oc][ic] * h[ic];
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

}

void HyRenderEngine::Impl::shade_reference_full168(
    std::span<const uint8_t> host_shade32,
    std::span<const uint8_t> host_aux16,
    std::span<uint32_t> host_out_rgb_r11g11b10,
    std::span<uint16_t> host_out_hidden_fp16) const {
    const uint32_t width = this->width;
    const uint32_t height = this->height;
    const size_t pixel_count = static_cast<size_t>(width) * height;
    const uint32_t halo_w = width + 2u;
    const uint32_t halo_h = height + 2u;
    const bool has_aux = !host_aux16.empty();

    std::vector<float> x(pixel_count * 32u, 0.0f);
    std::vector<float> gate(pixel_count, 0.0f);
    std::vector<float> h(pixel_count * 32u, 0.0f);
    std::vector<float> hnext(pixel_count * 32u, 0.0f);
    std::vector<float> fused(pixel_count * 32u, 0.0f);
    std::vector<float> padded(static_cast<size_t>(halo_h) * halo_w * 32u, 0.0f);

    for (size_t p = 0; p < pixel_count; ++p) {
        PackedPixelStick stick{};
        std::memcpy(&stick, host_shade32.data() + p * kGBufferStickBytes,
                    sizeof(PackedPixelStick));
        float* xv = x.data() + p * 32u;
        xv[0] = half_bits_to_float(stick.oct_normal_xy[0]);
        xv[1] = half_bits_to_float(stick.oct_normal_xy[1]);
        xv[2] = half_bits_to_float(stick.log_depth);
        xv[3] = half_bits_to_float(stick.roughness_edge_prior);
        xv[4] = static_cast<float>(stick.mat_id) / 65535.0f;
        xv[5] = static_cast<float>(stick.uv_packed) / 65535.0f;
        xv[6] = half_bits_to_float(stick.light_dir_env_code[0]);
        xv[7] = half_bits_to_float(stick.light_dir_env_code[1]);
        for (uint32_t c = 0; c < kHiddenChannels; ++c) {
            xv[8u + c] = half_bits_to_float(stick.warped_prev_hidden[c]);
        }
        if (has_aux) {
            MotionAuxStick aux{};
            std::memcpy(&aux, host_aux16.data() + p * kMotionAuxStickBytes,
                        sizeof(MotionAuxStick));
            xv[16] = half_bits_to_float(aux.camera_mv[0]);
            xv[17] = half_bits_to_float(aux.camera_mv[1]);
            xv[18] = half_bits_to_float(aux.object_mv[0]);
            xv[19] = half_bits_to_float(aux.object_mv[1]);
            xv[20] = half_bits_to_float(aux.linear_depth);
            xv[21] = static_cast<float>(aux.occlusion_mask) / 65535.0f;
            xv[22] = static_cast<float>(aux.ui_mask) / 65535.0f;
            xv[23] = static_cast<float>(aux.reactive_disocclusion_mask) / 65535.0f;
            xv[24] = std::fabs(xv[16]);
            xv[25] = std::fabs(xv[18]);
            xv[26] = std::fabs(xv[17]);
            xv[27] = std::fabs(xv[19]);
            xv[28] = (aux.occlusion_mask & kOcclusionMaskOccluded) ? 1.0f : 0.0f;
            xv[29] = (aux.ui_mask != 0u) ? 1.0f : 0.0f;
            xv[30] = (aux.reactive_disocclusion_mask != 0u) ? 1.0f : 0.0f;
            xv[31] = std::sqrt(xv[16] * xv[16] + xv[17] * xv[17] +
                               xv[18] * xv[18] + xv[19] * xv[19]);
        }
        const float lx = xv[6];
        const float ly = xv[7];
        gate[p] = (lx == 0.0f && ly == 0.0f)
                      ? 0.0f
                      : std::clamp(1.5f * std::sqrt(lx * lx + ly * ly), 0.0f, 1.0f);
    }

    for (size_t p = 0; p < pixel_count; ++p) {
        const float* xv = x.data() + p * 32u;
        float* hv = h.data() + p * 32u;
        for (uint32_t o = 0; o < 32u; ++o) {
            const float* row = f_stage0.data() + o * 32u;
            float acc = 0.0f;
            for (uint32_t i = 0; i < 32u; ++i) {
                acc += row[i] * xv[i];
            }
            hv[o] = silu_stable(acc);
        }
    }
    // The reference build uses -ffp-contract=off; compute plain accumulations
    // without FMA contraction to stay deterministic across compilers.

    for (uint32_t layer = 0; layer < 4u; ++layer) {
        // Build clamp-to-edge padded activation for this layer.
        for (uint32_t py = 0; py < halo_h; ++py) {
            const uint32_t cy = clamp_to_u32(static_cast<std::int64_t>(py) - 1,
                                             height);
            for (uint32_t px = 0; px < halo_w; ++px) {
                const uint32_t cx = clamp_to_u32(static_cast<std::int64_t>(px) - 1,
                                                 width);
                const float* src = h.data() + (static_cast<size_t>(cy) * width + cx) * 32u;
                float* dst = padded.data() + (static_cast<size_t>(py) * halo_w + px) * 32u;
                std::memcpy(dst, src, 32u * sizeof(float));
            }
        }
        for (uint32_t py = 0; py < height; ++py) {
            for (uint32_t px = 0; px < width; ++px) {
                const size_t p = static_cast<size_t>(py) * width + px;
                float acc[32] = {};
                for (uint32_t tap = 0; tap < 9u; ++tap) {
                    const uint32_t dy = tap / 3u;
                    const uint32_t dx = tap % 3u;
                    const float* patch =
                        padded.data() + (static_cast<size_t>(py + dy) * halo_w + (px + dx)) * 32u;
                    const float* w = f_rep[layer][tap].data();
                    for (uint32_t o = 0; o < 32u; ++o) {
                        const float* row = w + o * 32u;
                        float dot = 0.0f;
                        for (uint32_t i = 0; i < 32u; ++i) {
                            dot += row[i] * patch[i];
                        }
                        acc[o] += dot;
                    }
                }
                const float* hv = h.data() + p * 32u;
                float* ov = hnext.data() + p * 32u;
                for (uint32_t o = 0; o < 32u; ++o) {
                    ov[o] = silu_stable(0.9f * hv[o] + acc[o]);
                }
            }
        }
        h.swap(hnext);
    }

    for (size_t p = 0; p < pixel_count; ++p) {
        const float* xv = x.data() + p * 32u;
        float hist[32];
        for (uint32_t i = 0; i < 32u; ++i) {
            hist[i] = xv[8u + (i % 8u)];
        }
        float alpha = 0.35f;
        if (has_aux) {
            MotionAuxStick aux{};
            std::memcpy(&aux, host_aux16.data() + p * kMotionAuxStickBytes,
                        sizeof(MotionAuxStick));
            const bool invalid =
                (aux.occlusion_mask & kOcclusionMaskOccluded) != 0u ||
                aux.ui_mask != 0u || aux.reactive_disocclusion_mask != 0u;
            alpha = invalid ? 0.0f : 0.35f;
        }
        const float* hv = h.data() + p * 32u;
        float* fv = fused.data() + p * 32u;
        for (uint32_t o = 0; o < 32u; ++o) {
            const float* rcur = f_s5_cur.data() + o * 32u;
            const float* rhist = f_s5_hist.data() + o * 32u;
            float acc = 0.0f;
            for (uint32_t i = 0; i < 32u; ++i) {
                acc += rcur[i] * hv[i] + alpha * rhist[i] * hist[i];
            }
            fv[o] = silu_stable(0.85f * hv[o] + acc);
        }
    }

    const uint32_t out_w = width * kUpscaleFactor;
    uint32_t* const out_rgb = host_out_rgb_r11g11b10.data();
    uint16_t* const out_hidden = host_out_hidden_fp16.data();
    for (size_t p = 0; p < pixel_count; ++p) {
        const float* fv = fused.data() + p * 32u;
        const uint32_t py = static_cast<uint32_t>(p / width);
        const uint32_t px = static_cast<uint32_t>(p % width);
        for (uint32_t subpixel = 0; subpixel < 4u; ++subpixel) {
            const float* w = f_rgb[subpixel].data();
            float color[3] = {};
            for (uint32_t o = 0; o < 3u; ++o) {
                const float* row = w + o * 32u;
                float acc = 0.0f;
                for (uint32_t i = 0; i < 32u; ++i) {
                    acc += row[i] * fv[i];
                }
                color[o] = std::clamp(acc, 0.0f, 1.0f) * gate[p];
            }
            const uint32_t oy = py * 2u + (subpixel >> 1u);
            const uint32_t ox = px * 2u + (subpixel & 1u);
            out_rgb[static_cast<size_t>(oy) * out_w + ox] =
                pack_r11g11b10(color[0], color[1], color[2]);
        }
        for (uint32_t pair = 0; pair < 4u; ++pair) {
            const float* w = f_hidden[pair].data();
            for (uint32_t j = 0; j < 2u; ++j) {
                const float* row = w + j * 32u;
                float acc = 0.0f;
                for (uint32_t i = 0; i < 32u; ++i) {
                    acc += row[i] * fv[i];
                }
                out_hidden[p * 8u + pair * 2u + j] =
                    float_to_half_bits(silu_stable(acc));
            }
        }
    }
}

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
    const size_t aux_bytes = static_cast<size_t>(pixels) * kMotionAuxStickBytes;
    const size_t output_words =
        static_cast<size_t>(pixels) * kOutputWordsPerInputPixel;
    const size_t hidden_words = static_cast<size_t>(pixels) * kHiddenChannels;
    if (input_bytes / kGBufferStickBytes != static_cast<size_t>(pixels) ||
        aux_bytes / kMotionAuxStickBytes != static_cast<size_t>(pixels) ||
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
    impl->aux_bytes = aux_bytes;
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
    constexpr size_t kExpectedLegacyBytes =
        static_cast<size_t>(kReferenceModelTiles) * kBfp8TileBytes;
    constexpr size_t kExpectedFullBytes =
        static_cast<size_t>(kFullModelTiles) * kBfp8TileBytes;
    const bool upload_full = packed_bfp8_tiles.size() == kExpectedFullBytes;
    if (packed_bfp8_tiles.size() != kExpectedLegacyBytes && !upload_full) {
        throw std::invalid_argument(
            "upload_weights_bfp8: expected " + std::to_string(kExpectedLegacyBytes) +
            " or " + std::to_string(kExpectedFullBytes) + " bytes, got " +
            std::to_string(packed_bfp8_tiles.size()));
    }

    if (upload_full) {
        const std::vector<float> all =
            unpack_bfp8_b_tiles(packed_bfp8_tiles, kFullModelTiles);
        const float beta0[4] = {0.4f, 0.3f, 0.2f, 0.1f};
        const float gamma[4] = {0.5f, 0.25f, 0.15f, 0.10f};
        const float delta[6] = {0.4f, 0.25f, 0.15f, 0.10f, 0.07f, 0.03f};
        auto tile = [&](uint32_t index) -> const float* {
            return all.data() + static_cast<size_t>(index) * kBfp8TileElements;
        };
        std::fill(impl_->f_stage0.begin(), impl_->f_stage0.end(), 0.0f);
        for (uint32_t b = 0; b < 4u; ++b) {
            const float* src = tile(kStage0TileBase + b);
            for (size_t i = 0; i < 1024u; ++i) {
                impl_->f_stage0[i] += beta0[b] * src[i];
            }
        }
        for (uint32_t l = 0; l < 4u; ++l) {
            for (uint32_t tap = 0; tap < 9u; ++tap) {
                auto& dst = impl_->f_rep[l][tap];
                std::fill(dst.begin(), dst.end(), 0.0f);
                const uint32_t base_tile =
                    kStage1TileBase + l * kTilesPerRepConvLayer + tap * 4u;
                for (uint32_t b = 0; b < 4u; ++b) {
                    const float* src = tile(base_tile + b);
                    for (size_t i = 0; i < 1024u; ++i) {
                        dst[i] += gamma[b] * src[i];
                    }
                }
            }
        }
        std::fill(impl_->f_s5_cur.begin(), impl_->f_s5_cur.end(), 0.0f);
        std::fill(impl_->f_s5_hist.begin(), impl_->f_s5_hist.end(), 0.0f);
        for (uint32_t b = 0; b < 6u; ++b) {
            const float* cur = tile(kStage5TileBase + b * 2u);
            const float* hist = tile(kStage5TileBase + b * 2u + 1u);
            for (size_t i = 0; i < 1024u; ++i) {
                impl_->f_s5_cur[i] += delta[b] * cur[i];
                impl_->f_s5_hist[i] += delta[b] * hist[i];
            }
        }
        for (uint32_t s = 0; s < 4u; ++s) {
            std::memcpy(impl_->f_rgb[s].data(), tile(kStage6RgbTileBase + s),
                        1024u * sizeof(float));
            std::memcpy(impl_->f_hidden[s].data(), tile(kStage6HiddenTileBase + s),
                        1024u * sizeof(float));
        }
        impl_->full_model = true;
        impl_->weights_loaded = true;
        impl_->has_previous_frame = false;
        impl_->prev_rgb.clear();
        impl_->prev_hidden.clear();
        return;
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
    impl_->full_model = false;
    impl_->weights_loaded = true;
    impl_->has_previous_frame = false;
    impl_->prev_rgb.clear();
    impl_->prev_hidden.clear();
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

    if (im.full_model) {
        im.shade_reference_full168(host_gbuffer_sticks_32b, {}, host_out_rgb_r11g11b10,
                                   host_out_hidden_fp16);
    } else {
        im.shade_reference(host_gbuffer_sticks_32b,
                           host_out_rgb_r11g11b10,
                           host_out_hidden_fp16);
    }
    ++im.frames_rendered;
}

namespace {

constexpr float kTemporalHistoryWeight = 0.35f;
constexpr float kTemporalCurrentWeight = 1.0f - kTemporalHistoryWeight;

void sample_bilinear(const float* image,
                     uint32_t width,
                     uint32_t height,
                     uint32_t channels,
                     float sx,
                     float sy,
                     float* out) noexcept {
    for (uint32_t c = 0; c < channels; ++c) {
        out[c] = temporal_bilinear_component(image, width, height, channels, c, sx, sy);
    }
}

} // namespace

void HyRenderEngine::render_frame_3d(std::span<const uint8_t> host_shade32,
                                     std::span<const uint8_t> host_aux16,
                                     std::span<uint32_t> host_out_rgb_r11g11b10,
                                     std::span<uint16_t> host_out_hidden_fp16) {
    if (!impl_) {
        throw std::runtime_error("render_frame_3d on moved-from HyRenderEngine");
    }
    Impl& im = *impl_;
    if (!im.weights_loaded) {
        throw std::runtime_error(
            "render_frame_3d called before upload_weights_bfp8");
    }
    if (host_shade32.size() != im.input_bytes) {
        throw std::invalid_argument(
            "render_frame_3d: shade input size mismatch: expected " +
            std::to_string(im.input_bytes) + " bytes, got " +
            std::to_string(host_shade32.size()));
    }
    if (host_aux16.size() != im.aux_bytes) {
        throw std::invalid_argument(
            "render_frame_3d: aux input size mismatch: expected " +
            std::to_string(im.aux_bytes) + " bytes, got " +
            std::to_string(host_aux16.size()));
    }
    if (host_out_rgb_r11g11b10.size() != im.output_words) {
        throw std::invalid_argument(
            "render_frame_3d: output RGB size mismatch: expected " +
            std::to_string(im.output_words) + " words, got " +
            std::to_string(host_out_rgb_r11g11b10.size()));
    }
    if (host_out_hidden_fp16.size() != im.hidden_words) {
        throw std::invalid_argument(
            "render_frame_3d: output hidden size mismatch: expected " +
            std::to_string(im.hidden_words) + " words, got " +
            std::to_string(host_out_hidden_fp16.size()));
    }

    if (im.full_model) {
        im.shade_reference_full168(host_shade32, host_aux16, host_out_rgb_r11g11b10,
                                   host_out_hidden_fp16);
        ++im.frames_rendered;
        return;
    }

    im.shade_reference(host_shade32, host_out_rgb_r11g11b10, host_out_hidden_fp16);

    const uint32_t width = im.width;
    const uint32_t height = im.height;
    const size_t pixel_count = static_cast<size_t>(width) * height;
    const uint32_t out_w = width * kUpscaleFactor;
    const uint32_t out_h = height * kUpscaleFactor;
    const size_t out_pixel_count = static_cast<size_t>(out_w) * out_h;

    // Decode the freshly shaded current frame into the golden reference's float layout.
    std::vector<float> cur_rgb(out_pixel_count * 3u);
    for (size_t i = 0; i < out_pixel_count; ++i) {
        unpack_r11g11b10(host_out_rgb_r11g11b10[i],
                         cur_rgb[3u * i + 0u], cur_rgb[3u * i + 1u],
                         cur_rgb[3u * i + 2u]);
    }
    std::vector<float> cur_hidden(pixel_count * kHiddenChannels);
    for (size_t i = 0; i < pixel_count * kHiddenChannels; ++i) {
        cur_hidden[i] = half_bits_to_float(host_out_hidden_fp16[i]);
    }

    if (!im.has_previous_frame) {
        // Frame 0 returns the current frame verbatim and seeds history.
        im.prev_rgb = std::move(cur_rgb);
        im.prev_hidden = std::move(cur_hidden);
        im.has_previous_frame = true;
        ++im.frames_rendered;
        return;
    }

    const float out_w_last = static_cast<float>(out_w - 1u);
    const float out_h_last = static_cast<float>(out_h - 1u);
    const float in_w_last = static_cast<float>(width - 1u);
    const float in_h_last = static_cast<float>(height - 1u);
    uint32_t* const out_rgb = host_out_rgb_r11g11b10.data();
    uint16_t* const out_hidden = host_out_hidden_fp16.data();

    for (uint32_t py = 0; py < height; ++py) {
        for (uint32_t px = 0; px < width; ++px) {
            const size_t pixel = static_cast<size_t>(py) * width + px;
            MotionAuxStick stick{};
            std::memcpy(&stick,
                        host_aux16.data() + pixel * kMotionAuxStickBytes,
                        sizeof(MotionAuxStick));
            const float mv_x = half_bits_to_float(stick.camera_mv[0]) +
                               half_bits_to_float(stick.object_mv[0]);
            const float mv_y = half_bits_to_float(stick.camera_mv[1]) +
                               half_bits_to_float(stick.object_mv[1]);
            const float linear_depth = half_bits_to_float(stick.linear_depth);
            (void)linear_depth;

            const bool occluded =
                (stick.occlusion_mask & kOcclusionMaskOccluded) != 0u;
            const bool ui =
                (stick.ui_mask & (kUiMaskHud | kUiMaskSubtitle)) != 0u;
            const bool bad_history =
                (stick.reactive_disocclusion_mask &
                 (kReactiveDisocclusionMaskReactive |
                  kReactiveDisocclusionMaskDisoccluded)) != 0u;
            const bool history_ok = !occluded && !bad_history && !ui;

            // Hidden is warped at the 1x input resolution.
            const float hsx = static_cast<float>(px) + mv_x;
            const float hsy = static_cast<float>(py) + mv_y;
            const bool hidden_in_bounds = hsx >= 0.0f && hsx <= in_w_last &&
                                          hsy >= 0.0f && hsy <= in_h_last;
            const size_t hidden_base = pixel * kHiddenChannels;
            if (hidden_in_bounds && history_ok) {
                float warped[kHiddenChannels];
                sample_bilinear(im.prev_hidden.data(), width, height,
                                kHiddenChannels, hsx, hsy, warped);
                for (uint32_t c = 0; c < kHiddenChannels; ++c) {
                    const float blended =
                        kTemporalHistoryWeight * warped[c] +
                        kTemporalCurrentWeight * cur_hidden[hidden_base + c];
                    out_hidden[hidden_base + c] = float_to_half_bits(blended);
                }
            }
            // Otherwise out_hidden keeps the freshly shaded current values.

            // RGB is warped at the 2x output resolution.
            const float mv_x2 = 2.0f * mv_x;
            const float mv_y2 = 2.0f * mv_y;
            for (uint32_t dy = 0; dy < kUpscaleFactor; ++dy) {
                const uint32_t oy = py * kUpscaleFactor + dy;
                for (uint32_t dx = 0; dx < kUpscaleFactor; ++dx) {
                    const uint32_t ox = px * kUpscaleFactor + dx;
                    const float sx = static_cast<float>(ox) + mv_x2;
                    const float sy = static_cast<float>(oy) + mv_y2;
                    const bool in_bounds = sx >= 0.0f && sx <= out_w_last &&
                                           sy >= 0.0f && sy <= out_h_last;
                    if (!(in_bounds && history_ok)) {
                        continue;
                    }
                    const size_t out_index =
                        static_cast<size_t>(oy) * out_w + ox;
                    float warped[3];
                    sample_bilinear(im.prev_rgb.data(), out_w, out_h, 3u,
                                    sx, sy, warped);
                    const float* cur = cur_rgb.data() + out_index * 3u;
                    const float r = kTemporalHistoryWeight * warped[0] +
                                    kTemporalCurrentWeight * cur[0];
                    const float g = kTemporalHistoryWeight * warped[1] +
                                    kTemporalCurrentWeight * cur[1];
                    const float b = kTemporalHistoryWeight * warped[2] +
                                    kTemporalCurrentWeight * cur[2];
                    out_rgb[out_index] = pack_r11g11b10(r, g, b);
                }
            }
        }
    }

    // The current frame (not the blended output) becomes the next history anchor.
    im.prev_rgb = std::move(cur_rgb);
    im.prev_hidden = std::move(cur_hidden);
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

size_t HyRenderEngine::required_aux_bytes() const noexcept {
    return impl_ ? impl_->aux_bytes : 0u;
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
