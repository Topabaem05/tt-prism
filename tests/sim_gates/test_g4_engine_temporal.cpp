#include "hyrender/gbuffer_contract.hpp"
#include "hyrender/hyrender_engine.hpp"
#include "hyrender/weight_packer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace hyrender;

int g_failures = 0;

void check(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++g_failures;
    }
}

template <typename Fn>
bool throws_invalid_argument(Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

template <typename Fn>
bool throws_runtime_error(Fn&& fn) {
    try {
        fn();
    } catch (const std::runtime_error&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

std::vector<uint8_t> make_shade_sticks(uint32_t width, uint32_t height, float phase) {
    std::vector<uint8_t> bytes(static_cast<size_t>(width) * height * kGBufferStickBytes);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            PackedPixelStick stick{};
            const float fx = static_cast<float>(x) / static_cast<float>(width);
            const float fy = static_cast<float>(y) / static_cast<float>(height);
            stick.oct_normal_xy[0] = float_to_half_bits(phase * 0.5f + 0.4f * fx);
            stick.oct_normal_xy[1] = float_to_half_bits(-0.2f + 0.3f * fy);
            stick.log_depth = float_to_half_bits(0.3f + 0.5f * fy);
            stick.roughness_edge_prior = float_to_half_bits(0.25f + 0.5f * fx);
            stick.mat_id = static_cast<uint16_t>((x * 37u + y * 17u + static_cast<uint32_t>(phase * 100.0f)) & 0xffffu);
            stick.uv_packed = static_cast<uint16_t>((x * 11u + y * 29u) & 0xffffu);
            stick.light_dir_env_code[0] = float_to_half_bits(0.7f + 0.2f * phase);
            stick.light_dir_env_code[1] = float_to_half_bits(0.3f + 0.1f * phase);
            for (uint32_t c = 0; c < kHiddenChannels; ++c) {
                stick.warped_prev_hidden[c] = float_to_half_bits(
                    0.1f * static_cast<float>(c) + 0.25f * phase + 0.05f * fx);
            }
            std::memcpy(bytes.data() + (static_cast<size_t>(y) * width + x) * kGBufferStickBytes,
                        &stick, sizeof(stick));
        }
    }
    return bytes;
}

std::vector<uint8_t> make_zero_aux(uint32_t width, uint32_t height) {
    return std::vector<uint8_t>(
        static_cast<size_t>(width) * height * kMotionAuxStickBytes, 0u);
}

void write_aux(std::vector<uint8_t>& aux, uint32_t width,
               uint32_t px, uint32_t py, const MotionAuxStick& stick) {
    std::memcpy(aux.data() + (static_cast<size_t>(py) * width + px) * kMotionAuxStickBytes,
                &stick, sizeof(stick));
}

std::vector<uint8_t> make_mask_aux(uint32_t width, uint32_t height) {
    auto aux = make_zero_aux(width, height);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            MotionAuxStick stick{};
            stick.camera_mv[0] = float_to_half_bits(0.25f);
            stick.camera_mv[1] = float_to_half_bits(-0.125f);
            stick.object_mv[0] = float_to_half_bits(-0.5f);
            stick.object_mv[1] = float_to_half_bits(0.25f);
            stick.linear_depth = float_to_half_bits(0.5f + 0.25f * static_cast<float>(y) /
                                                             static_cast<float>(height));
            const bool in_occlusion = x >= 4u && x < 12u && y >= 4u && y < 12u;
            const bool in_reactive = x >= 20u && x < 28u && y >= 4u && y < 12u;
            const bool in_disoccluded = x >= 36u && x < 44u && y >= 4u && y < 12u;
            const bool in_ui_hud = x >= 4u && x < 12u && y >= 20u && y < 28u;
            const bool in_ui_subtitle = x >= 20u && x < 28u && y >= 20u && y < 28u;
            if (in_occlusion) {
                stick.occlusion_mask = kOcclusionMaskOccluded;
            }
            if (in_reactive) {
                stick.reactive_disocclusion_mask |= kReactiveDisocclusionMaskReactive;
            }
            if (in_disoccluded) {
                stick.reactive_disocclusion_mask |= kReactiveDisocclusionMaskDisoccluded;
            }
            if (in_ui_hud) {
                stick.ui_mask = kUiMaskHud;
            }
            if (in_ui_subtitle) {
                stick.ui_mask = kUiMaskSubtitle;
            }
            write_aux(aux, width, x, y, stick);
        }
    }
    // Out-of-bounds motion at an otherwise unmasked pixel must reject history.
    MotionAuxStick out_of_bounds{};
    out_of_bounds.object_mv[0] = float_to_half_bits(-200.0f);
    write_aux(aux, width, 2u, 2u, out_of_bounds);
    return aux;
}

void decode_rgb(const std::vector<uint32_t>& packed, std::vector<float>& rgb) {
    rgb.resize(packed.size() * 3u);
    for (size_t i = 0; i < packed.size(); ++i) {
        unpack_r11g11b10(packed[i], rgb[3u * i], rgb[3u * i + 1u], rgb[3u * i + 2u]);
    }
}

void decode_hidden(const std::vector<uint16_t>& packed, std::vector<float>& hidden) {
    hidden.resize(packed.size());
    for (size_t i = 0; i < packed.size(); ++i) {
        hidden[i] = half_bits_to_float(packed[i]);
    }
}

float test_bilinear(const std::vector<float>& image, uint32_t width, uint32_t height,
                    uint32_t channels, size_t channel, float sx, float sy) {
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

constexpr float kHistoryWeight = 0.35f;
constexpr float kCurrentWeight = 1.0f - kHistoryWeight;

void test_validation_and_moved_from(const RenderProfile& profile,
                                    const std::vector<uint8_t>& weights) {
    const uint32_t width = profile.width();
    const uint32_t height = profile.height();
    const size_t pixels = static_cast<size_t>(width) * height;

    HyRenderEngine engine(profile);
    check(engine.required_aux_bytes() == pixels * kMotionAuxStickBytes,
          "required_aux_bytes() == width*height*16");
    check(engine.required_aux_bytes() == width * height * 16u,
          "required_aux_bytes() matches explicit 16 B/px count");

    const auto shade = make_shade_sticks(width, height, 0.0f);
    const auto aux = make_zero_aux(width, height);
    std::vector<uint32_t> rgb(engine.required_output_words());
    std::vector<uint16_t> hidden(engine.required_hidden_words());

    check(throws_runtime_error([&]() {
              engine.render_frame_3d(shade, aux, rgb, hidden);
          }),
          "render_frame_3d rejects unloaded weights");
    check(engine.frames_rendered() == 0u, "unloaded rejection performs no work");

    engine.upload_weights_bfp8(weights);
    std::fill(rgb.begin(), rgb.end(), 0xdeadbeefu);
    std::fill(hidden.begin(), hidden.end(), static_cast<uint16_t>(0xbeefu));

    auto expect_size_reject = [&](const std::vector<uint8_t>& s,
                                  const std::vector<uint8_t>& a,
                                  std::vector<uint32_t>& r,
                                  std::vector<uint16_t>& h,
                                  const std::string& what) {
        check(throws_invalid_argument([&]() {
                  engine.render_frame_3d(s, a, r, h);
              }),
              what);
    };

    {
        auto s = shade;
        s.pop_back();
        expect_size_reject(s, aux, rgb, hidden, "reject short shade input");
    }
    {
        auto s = shade;
        s.push_back(0u);
        expect_size_reject(s, aux, rgb, hidden, "reject long shade input");
    }
    {
        auto a = aux;
        a.pop_back();
        expect_size_reject(shade, a, rgb, hidden, "reject short aux input");
    }
    {
        auto a = aux;
        a.push_back(0u);
        expect_size_reject(shade, a, rgb, hidden, "reject long aux input");
    }
    {
        auto r = rgb;
        r.pop_back();
        expect_size_reject(shade, aux, r, hidden, "reject short RGB output");
    }
    {
        auto r = rgb;
        r.push_back(0u);
        expect_size_reject(shade, aux, r, hidden, "reject long RGB output");
    }
    {
        auto h = hidden;
        h.pop_back();
        expect_size_reject(shade, aux, rgb, h, "reject short hidden output");
    }
    {
        auto h = hidden;
        h.push_back(0u);
        expect_size_reject(shade, aux, rgb, h, "reject long hidden output");
    }

    check(engine.frames_rendered() == 0u,
          "size validation rejections occur before any frame work");
    check(std::all_of(rgb.begin(), rgb.end(),
                      [](uint32_t v) { return v == 0xdeadbeefu; }),
          "RGB output untouched on rejected calls");
    check(std::all_of(hidden.begin(), hidden.end(),
                      [](uint16_t v) { return v == 0xbeefu; }),
          "hidden output untouched on rejected calls");

    HyRenderEngine moved(std::move(engine));
    check(engine.required_aux_bytes() == 0u,
          "moved-from required_aux_bytes returns 0");
    check(throws_runtime_error([&]() {
              engine.render_frame_3d(shade, aux, rgb, hidden);
          }),
          "moved-from render_frame_3d rejected");
    check(moved.required_aux_bytes() == pixels * kMotionAuxStickBytes,
          "moved-to engine keeps aux size");
}

void test_frame0_blend_and_history_anchor(const RenderProfile& profile,
                                          const std::vector<uint8_t>& weights,
                                          const std::vector<uint8_t>& shadeA,
                                          const std::vector<uint8_t>& shadeB,
                                          const std::vector<uint8_t>& auxZero,
                                          const std::vector<uint32_t>& refA_rgb,
                                          const std::vector<uint16_t>& refA_hidden,
                                          const std::vector<uint32_t>& refB_rgb,
                                          const std::vector<uint16_t>& refB_hidden) {
    const uint32_t width = profile.width();
    const uint32_t height = profile.height();
    const uint32_t out_w = width * kUpscaleFactor;
    const uint32_t out_h = height * kUpscaleFactor;

    HyRenderEngine engine(profile);
    engine.upload_weights_bfp8(weights);
    std::vector<uint32_t> rgb(engine.required_output_words());
    std::vector<uint16_t> hidden(engine.required_hidden_words());

    engine.render_frame_3d(shadeA, auxZero, rgb, hidden);
    check(rgb == refA_rgb, "frame 0 RGB equals normal render_frame");
    check(hidden == refA_hidden, "frame 0 hidden equals normal render_frame");
    check(engine.frames_rendered() == 1u, "frame 0 counts one rendered frame");
    const std::vector<uint32_t> frame0_rgb = rgb;
    const std::vector<uint16_t> frame0_hidden = hidden;

    // Zero-MV frame 1 must blend decoded history (frame 0) with current frame.
    engine.render_frame_3d(shadeB, auxZero, rgb, hidden);
    check(engine.frames_rendered() == 2u, "frame 1 counts one rendered frame");

    std::vector<float> prev_rgb;
    std::vector<float> prev_hidden;
    std::vector<float> cur_rgb;
    std::vector<float> cur_hidden;
    decode_rgb(frame0_rgb, prev_rgb);
    decode_hidden(frame0_hidden, prev_hidden);
    decode_rgb(refB_rgb, cur_rgb);
    decode_hidden(refB_hidden, cur_hidden);

    size_t rgb_mismatches = 0;
    size_t hidden_mismatches = 0;
    size_t blended_different = 0;
    for (size_t i = 0; i < rgb.size(); ++i) {
        const float r = kHistoryWeight * prev_rgb[3u * i] +
                        kCurrentWeight * cur_rgb[3u * i];
        const float g = kHistoryWeight * prev_rgb[3u * i + 1u] +
                        kCurrentWeight * cur_rgb[3u * i + 1u];
        const float b = kHistoryWeight * prev_rgb[3u * i + 2u] +
                        kCurrentWeight * cur_rgb[3u * i + 2u];
        if (rgb[i] != pack_r11g11b10(r, g, b)) {
            ++rgb_mismatches;
        }
        if (rgb[i] != frame0_rgb[i] && rgb[i] != refB_rgb[i]) {
            ++blended_different;
        }
    }
    for (size_t i = 0; i < hidden.size(); ++i) {
        const float blended = kHistoryWeight * prev_hidden[i] +
                              kCurrentWeight * cur_hidden[i];
        if (hidden[i] != float_to_half_bits(blended)) {
            ++hidden_mismatches;
        }
    }
    check(rgb_mismatches == 0u,
          "zero-MV frame 1 RGB matches weight-0.35 blend of decoded history/current");
    check(hidden_mismatches == 0u,
          "zero-MV frame 1 hidden matches weight-0.35 blend of decoded history/current");
    check(blended_different > 0u,
          "zero-MV frame 1 blends distinct history and current RGB values");

    // Frame 2 verifies history anchor is decoded current (B), not blended frame 1.
    engine.render_frame_3d(shadeA, auxZero, rgb, hidden);
    std::vector<float> anchor_rgb;
    std::vector<float> anchor_hidden;
    std::vector<float> frame2_cur_rgb;
    std::vector<float> frame2_cur_hidden;
    decode_rgb(refB_rgb, anchor_rgb);
    decode_hidden(refB_hidden, anchor_hidden);
    decode_rgb(refA_rgb, frame2_cur_rgb);
    decode_hidden(refA_hidden, frame2_cur_hidden);
    size_t frame2_rgb_mismatches = 0;
    size_t frame2_hidden_mismatches = 0;
    for (size_t i = 0; i < rgb.size(); ++i) {
        const float r = kHistoryWeight * anchor_rgb[3u * i] +
                        kCurrentWeight * frame2_cur_rgb[3u * i];
        const float g = kHistoryWeight * anchor_rgb[3u * i + 1u] +
                        kCurrentWeight * frame2_cur_rgb[3u * i + 1u];
        const float b = kHistoryWeight * anchor_rgb[3u * i + 2u] +
                        kCurrentWeight * frame2_cur_rgb[3u * i + 2u];
        if (rgb[i] != pack_r11g11b10(r, g, b)) {
            ++frame2_rgb_mismatches;
        }
    }
    for (size_t i = 0; i < hidden.size(); ++i) {
        const float blended = kHistoryWeight * anchor_hidden[i] +
                              kCurrentWeight * frame2_cur_hidden[i];
        if (hidden[i] != float_to_half_bits(blended)) {
            ++frame2_hidden_mismatches;
        }
    }
    check(frame2_rgb_mismatches == 0u,
          "frame 2 blends against decoded current frame from frame 1");
    check(frame2_hidden_mismatches == 0u,
          "frame 2 hidden blends against decoded current frame from frame 1");
    (void)out_w;
    (void)out_h;
}

void test_masks_warp_and_determinism(const RenderProfile& profile,
                                     const std::vector<uint8_t>& weights,
                                     const std::vector<uint8_t>& shadeA,
                                     const std::vector<uint8_t>& shadeB,
                                     const std::vector<uint8_t>& auxZero,
                                     const std::vector<uint8_t>& auxMask,
                                     const std::vector<uint32_t>& refA_rgb,
                                     const std::vector<uint16_t>& refA_hidden,
                                     const std::vector<uint32_t>& refB_rgb,
                                     const std::vector<uint16_t>& refB_hidden) {
    const uint32_t width = profile.width();
    const uint32_t height = profile.height();
    const uint32_t out_w = width * kUpscaleFactor;
    const uint32_t out_h = height * kUpscaleFactor;

    HyRenderEngine e1(profile);
    HyRenderEngine e2(profile);
    e1.upload_weights_bfp8(weights);
    e2.upload_weights_bfp8(weights);
    std::vector<uint32_t> rgb1(e1.required_output_words());
    std::vector<uint16_t> hid1(e1.required_hidden_words());
    std::vector<uint32_t> rgb2(e2.required_output_words());
    std::vector<uint16_t> hid2(e2.required_hidden_words());

    e1.render_frame_3d(shadeA, auxZero, rgb1, hid1);
    e2.render_frame_3d(shadeA, auxZero, rgb2, hid2);
    check(rgb1 == rgb2 && hid1 == hid2, "deterministic frame 0 across engines");

    e1.render_frame_3d(shadeB, auxMask, rgb1, hid1);
    e2.render_frame_3d(shadeB, auxMask, rgb2, hid2);
    check(rgb1 == rgb2, "deterministic masked/MV frame 1 RGB");
    check(hid1 == hid2, "deterministic masked/MV frame 1 hidden");

    auto check_forced_region = [&](uint32_t x0, uint32_t x1,
                                   uint32_t y0, uint32_t y1,
                                   const std::string& name) {
        bool rgb_ok = true;
        bool hidden_ok = true;
        for (uint32_t py = y0; py < y1; ++py) {
            for (uint32_t px = x0; px < x1; ++px) {
                const size_t hp = (static_cast<size_t>(py) * width + px) * kHiddenChannels;
                for (uint32_t c = 0; c < kHiddenChannels; ++c) {
                    if (hid1[hp + c] != refB_hidden[hp + c]) {
                        hidden_ok = false;
                    }
                }
                for (uint32_t dy = 0; dy < kUpscaleFactor; ++dy) {
                    for (uint32_t dx = 0; dx < kUpscaleFactor; ++dx) {
                        const size_t oy = py * kUpscaleFactor + dy;
                        const size_t ox = px * kUpscaleFactor + dx;
                        const size_t oi = oy * out_w + ox;
                        if (rgb1[oi] != refB_rgb[oi]) {
                            rgb_ok = false;
                        }
                    }
                }
            }
        }
        check(rgb_ok, name + " RGB forced to current frame");
        check(hidden_ok, name + " hidden forced to current frame");
    };

    check_forced_region(4u, 12u, 4u, 12u, "occlusion mask");
    check_forced_region(20u, 28u, 4u, 12u, "reactive mask");
    check_forced_region(36u, 44u, 4u, 12u, "disocclusion mask");
    check_forced_region(4u, 12u, 20u, 28u, "UI HUD mask");
    check_forced_region(20u, 28u, 20u, 28u, "UI subtitle mask");
    check_forced_region(2u, 3u, 2u, 3u, "out-of-bounds history");

    // Unmasked pixel with fractional camera+object MV exercises bilinear warp.
    const uint32_t px = 128u;
    const uint32_t py = 128u;
    const float mv_x = 0.25f + (-0.5f);
    const float mv_y = -0.125f + 0.25f;
    std::vector<float> prev_rgb;
    std::vector<float> prev_hidden;
    std::vector<float> cur_rgb;
    std::vector<float> cur_hidden;
    decode_rgb(refA_rgb, prev_rgb);
    decode_hidden(refA_hidden, prev_hidden);
    decode_rgb(refB_rgb, cur_rgb);
    decode_hidden(refB_hidden, cur_hidden);

    const float hsx = static_cast<float>(px) + mv_x;
    const float hsy = static_cast<float>(py) + mv_y;
    bool hidden_warp_ok = true;
    const size_t hp = (static_cast<size_t>(py) * width + px) * kHiddenChannels;
    for (uint32_t c = 0; c < kHiddenChannels; ++c) {
        const float warped = test_bilinear(prev_hidden, width, height,
                                           kHiddenChannels, c, hsx, hsy);
        const float blended = kHistoryWeight * warped +
                              kCurrentWeight * cur_hidden[hp + c];
        if (hid1[hp + c] != float_to_half_bits(blended)) {
            hidden_warp_ok = false;
        }
    }
    check(hidden_warp_ok, "unmasked hidden warps at 1x with camera+object MV");

    bool rgb_warp_ok = true;
    size_t rgb_warps_differ_from_current = 0;
    for (uint32_t dy = 0; dy < kUpscaleFactor; ++dy) {
        for (uint32_t dx = 0; dx < kUpscaleFactor; ++dx) {
            const uint32_t ox = px * kUpscaleFactor + dx;
            const uint32_t oy = py * kUpscaleFactor + dy;
            const size_t oi = static_cast<size_t>(oy) * out_w + ox;
            const float sx = static_cast<float>(ox) + 2.0f * mv_x;
            const float sy = static_cast<float>(oy) + 2.0f * mv_y;
            float warped[3];
            for (uint32_t c = 0; c < 3u; ++c) {
                warped[c] = test_bilinear(prev_rgb, out_w, out_h, 3u, c, sx, sy);
            }
            const float r = kHistoryWeight * warped[0] +
                            kCurrentWeight * cur_rgb[3u * oi];
            const float g = kHistoryWeight * warped[1] +
                            kCurrentWeight * cur_rgb[3u * oi + 1u];
            const float b = kHistoryWeight * warped[2] +
                            kCurrentWeight * cur_rgb[3u * oi + 2u];
            if (rgb1[oi] != pack_r11g11b10(r, g, b)) {
                rgb_warp_ok = false;
            }
            if (rgb1[oi] != refB_rgb[oi]) {
                ++rgb_warps_differ_from_current;
            }
        }
    }
    check(rgb_warp_ok, "unmasked RGB warps at 2x with camera+object MV");
    check(rgb_warps_differ_from_current > 0u,
          "unmasked RGB blend uses previous history");
    (void)out_h;
}

} // namespace

int main() {
    std::cout << "=== Gate G4: engine 3D temporal SR path (MotionAuxStick) ===\n";
    const RenderProfile profile = profile_sim_micro();
    const uint32_t width = profile.width();
    const uint32_t height = profile.height();
    const std::vector<uint8_t> weights = pack_reference_model_weights();

    test_validation_and_moved_from(profile, weights);

    const auto shadeA = make_shade_sticks(width, height, 0.25f);
    const auto shadeB = make_shade_sticks(width, height, 1.75f);
    const auto auxZero = make_zero_aux(width, height);
    const auto auxMask = make_mask_aux(width, height);

    HyRenderEngine ref_engine(profile);
    ref_engine.upload_weights_bfp8(weights);
    std::vector<uint32_t> refA_rgb(ref_engine.required_output_words());
    std::vector<uint16_t> refA_hidden(ref_engine.required_hidden_words());
    ref_engine.render_frame(shadeA, refA_rgb, refA_hidden);
    std::vector<uint32_t> refB_rgb(ref_engine.required_output_words());
    std::vector<uint16_t> refB_hidden(ref_engine.required_hidden_words());
    ref_engine.render_frame(shadeB, refB_rgb, refB_hidden);

    test_frame0_blend_and_history_anchor(profile, weights, shadeA, shadeB, auxZero,
                                         refA_rgb, refA_hidden, refB_rgb, refB_hidden);
    test_masks_warp_and_determinism(profile, weights, shadeA, shadeB, auxZero,
                                    auxMask, refA_rgb, refA_hidden,
                                    refB_rgb, refB_hidden);

    if (g_failures == 0) {
        std::cout << "PASS: Gate G4 engine temporal\n";
        return 0;
    }
    std::cerr << "FAILED: Gate G4 engine temporal with " << g_failures
              << " failure(s)\n";
    return 1;
}

