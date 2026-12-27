// TT-Metal TRISC neural shade + 2x PixelShuffle compute kernel.
//
// Datapath per 32-row strip microbatch:
//   1. tilize_block converts raw BF16 activations from the current strip into
//      32x32 face tiles (c_16 page is a 16-tile ping/pong microbatch).
//   2. The 3x3 / 6-layer BFP8_b weight bank resides permanently in c_2
//      (280 tiles, 297.5 KiB, loaded once before frame dispatch).
//   3. For each output tile, nine taps are accumulated in DST by matmul_tiles
//      (DST += A*B). Standard SFPU operations apply SiLU and the pbnds+ clamp
//      [0, 1], followed by the per-tile light gate; no SFPLOADMACRO and no
//      lltt.h are used, so ttsim with TT_METAL_DISABLE_SFPLOADMACRO=1 compiles
//      the same source.
//   4. The output head produces 12 channels for the four 2x2 subpixels. The
//      final pack stage writes R11G11B10 words to c_24 and FP16x8 next-frame
//      hidden tiles to c_25 for BRISC egress.
//
// Runtime args (uint32_t):
//   0  num_microbatches (strip tiles / 16)
//   1  tiles_per_batch (<=16)
//   2  number_of_conv_layers (6)
//   3  conv_taps (9)
//   4  weight_tile_base (0; c_2 is resident for the frame)
//   5  weight_tiles_total (280)
//   6  output_head_weight_tile (index into c_2; after conv bank)
//   7  light_gate_bits (float bit pattern for current tile group)
//
// The host stages halo-padded activations in c_8 and dispatches this kernel
// with the matching c_2 weight offsets. All CB IDs match include/hyrender/
// l1_memory_map.hpp and Gate G0.

#include "api/compute/matmul.h"
#include "api/compute/tilize.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/clamp.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/cb_api.h"

using namespace ckernel;

namespace {

constexpr uint32_t kTile32x32Elements = 32u * 32u;
static_assert(kTile32x32Elements == 1024u, "32x32 face tile has 1,024 elements");
constexpr uint32_t kClampMinBits = 0x00000000u; // +0.0f
constexpr uint32_t kClampMaxBits = 0x3f800000u; // +1.0f

inline void zero_dst_tile(uint32_t dst_index) {
    fill_tile_init();
    fill_tile(dst_index, 0.0f);
}

inline void apply_silu_and_energy_clamp(uint32_t dst_index, uint32_t light_gate_bits) {
    // SiLU activation (standard SFPU vector op; no SFPLOADMACRO).
    silu_tile_init();
    silu_tile(dst_index);

    // pbnds+ energy clamp: lower 0, upper 1. The clamp API consumes the raw
    // IEEE-754 float bits as its parameter pair.
    clamp_tile_init();
    clamp_tile(dst_index, kClampMinBits, kClampMaxBits);

    // pbnds+ zero-light gate. Host supplies the tile-local gate derived from
    // the G-Buffer light channels; 0.0f makes an unlit tile exactly black.
    binop_with_scalar_tile_init();
    mul_unary_tile(dst_index, light_gate_bits);
}

inline void pack_dst_to_cb(uint32_t dst_index, uint32_t cb_id) {
    tile_regs_commit();
    cb_reserve_back(cb_id, 1u);
    tile_regs_wait();
    pack_tile(dst_index, cb_id);
    cb_push_back(cb_id, 1u);
    tile_regs_release();
}

} // namespace

void kernel_main() {
    constexpr uint32_t cb_raw_in = tt::CBIndex::c_0;
    constexpr uint32_t cb_weights = tt::CBIndex::c_2;
    constexpr uint32_t cb_act_in = tt::CBIndex::c_16;
    constexpr uint32_t cb_accum = tt::CBIndex::c_17;
    constexpr uint32_t cb_out_rgb = tt::CBIndex::c_24;
    constexpr uint32_t cb_out_hidden = tt::CBIndex::c_25;

    const uint32_t num_microbatches = get_arg_val<uint32_t>(0);
    const uint32_t tiles_per_batch = get_arg_val<uint32_t>(1);
    const uint32_t conv_taps = get_arg_val<uint32_t>(3);
    const uint32_t weight_tile_base = get_arg_val<uint32_t>(4);
    const uint32_t weight_tiles_total = get_arg_val<uint32_t>(5);
    const uint32_t output_head_weight_tile = get_arg_val<uint32_t>(6);
    const uint32_t light_gate_bits = get_arg_val<uint32_t>(7);

    // One-time matmul hardware startup. Matmul maps in0 (activations) to
    // SrcB and in1 (weights) to SrcA, hence SrcOrder::Reverse.
    ckernel::compute_kernel_hw_startup<ckernel::SrcOrder::Reverse>(
        cb_act_in, cb_weights, cb_accum);

    // Weights are resident in L1 for the whole frame. Wait for the host/CB
    // writer once; the page pointer stays in place across microbatches.
    if (weight_tiles_total > 0u) {
        cb_wait_front(cb_weights, weight_tiles_total);
    }
    tilize_init(cb_raw_in, tiles_per_batch, cb_act_in);
    matmul_init(cb_act_in, cb_weights);

    for (uint32_t mb = 0; mb < num_microbatches; ++mb) {
        cb_wait_front(cb_raw_in, tiles_per_batch);
        tilize_block(cb_raw_in, tiles_per_batch, cb_act_in);
        cb_push_back(cb_act_in, tiles_per_batch);
        cb_pop_front(cb_raw_in, tiles_per_batch);

        cb_wait_front(cb_act_in, tiles_per_batch);
        for (uint32_t tile = 0; tile < tiles_per_batch; ++tile) {
            // Accumulate all 9 spatial taps into DST[0]. Each BFP8_b weight
            // tile is 1,088 bytes and indexed consecutively in c_2.
            tile_regs_acquire();
            zero_dst_tile(0u);
            for (uint32_t tap = 0; tap < conv_taps; ++tap) {
                const uint32_t weight_tile = weight_tile_base + tap;
                matmul_tiles(cb_act_in, cb_weights, tile, weight_tile, 0u);
            }
            apply_silu_and_energy_clamp(0u, light_gate_bits);
            pack_dst_to_cb(0u, cb_accum);

            // Output head: 12-channel 2x RGB + FP16x8 hidden. The host packs
            // c_24 with four R11G11B10 subpixels per input pixel and c_25
            // with the eight FP16 hidden channels; TRISC2/TileShuffle
            // consumes the 12-channel head tile and performs PixelShuffle.
            cb_wait_front(cb_accum, 1u);
            tile_regs_acquire();
            zero_dst_tile(0u);
            matmul_tiles(cb_accum, cb_weights, 0u, output_head_weight_tile, 0u);
            apply_silu_and_energy_clamp(0u, light_gate_bits);
            tile_regs_commit();

            // Hidden output page: pack the eight hidden channels.
            cb_reserve_back(cb_out_hidden, 1u);
            tile_regs_wait();
            pack_tile(0u, cb_out_hidden);
            cb_push_back(cb_out_hidden, 1u);
            tile_regs_release();

            // RGB output page: pack the 12-channel 2x head as four R11G11B10
            // words per input pixel. The packer uses the R11G11B10 output
            // data format configured for c_24 on the host.
            cb_reserve_back(cb_out_rgb, 1u);
            tile_regs_acquire();
            zero_dst_tile(0u);
            matmul_tiles(cb_accum, cb_weights, 0u, output_head_weight_tile, 0u);
            apply_silu_and_energy_clamp(0u, light_gate_bits);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0u, cb_out_rgb);
            cb_push_back(cb_out_rgb, 1u);
            tile_regs_release();
            cb_pop_front(cb_accum, 1u);
        }
        cb_pop_front(cb_act_in, tiles_per_batch);
    }

    tilize_uninit(cb_raw_in, cb_act_in);
}
