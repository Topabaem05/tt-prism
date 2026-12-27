// Real TT-Metal 0.85 + ttsim functional verification of the nonzero-strip
// 48 B/px BRISC path.
//
// The host configures c_0 as a 98,304-byte double strip (32x32x48x2) with
// 64-byte pages, allocates 64x64x48-byte DRAM input and output buffers with
// 1536-byte pages, writes a deterministic per-byte pattern, launches the
// RISCV_0 probe on a 2x2 core grid, waits, reads the output, and requires a
// byte-identical match for all 196,608 bytes.

#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/data_formats/data_format.hpp>

#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tt;
using namespace tt::tt_metal;

namespace {

constexpr uint32_t kGridX = 2u;
constexpr uint32_t kGridY = 2u;
constexpr uint32_t kGridCores = kGridX * kGridY;
constexpr uint32_t kCoreW = 32u;
constexpr uint32_t kCoreH = 32u;
constexpr uint32_t kStripH = 32u;
constexpr uint32_t kNumberOfStrips = 1u;
constexpr uint32_t kInputWidth = 64u;
constexpr uint32_t kInputHeight = 64u;
constexpr uint32_t kBytesPerPixel = 48u;

constexpr uint32_t kRowBytes = kCoreW * kBytesPerPixel;       // 1536 B
constexpr uint32_t kInputRowPitch = kInputWidth * kBytesPerPixel; // 3072 B
constexpr uint32_t kStripBytes = kStripH * kRowBytes;         // 49152 B
constexpr uint32_t kCBytes = 2u * kStripBytes;                // 98304 B
constexpr uint32_t kCBPageSize = 64u;
constexpr uint32_t kCBNumPages = kCBytes / kCBPageSize;       // 1536
constexpr uint32_t kTotalBytes =
    kInputWidth * kInputHeight * kBytesPerPixel;              // 196608 B
constexpr uint32_t kOutputSentinel = 0xCCCCCCCCu;
constexpr size_t kMaxReportedMismatches = 16u;

static_assert(kCoreW == 32u && kCoreH == 32u && kStripH == 32u,
              "probe geometry must remain 32x32 with strip_h=32");
static_assert(kInputWidth == kGridX * kCoreW &&
                  kInputHeight == kGridY * kCoreH,
              "64x64 input must be tiled by the 2x2 grid of 32x32 cores");
static_assert(kRowBytes == 1536u, "core row must be 1536 bytes");
static_assert(kStripBytes == 49152u, "one 32-row shard must be 49152 bytes");
static_assert(kCBytes == 98304u, "c_0 double strip must be 98304 bytes");
static_assert((kCBytes % kCBPageSize) == 0u, "c_0 must divide into 64-byte pages");
static_assert((kStripBytes % kCBPageSize) == 0u,
              "one strip must divide into 64-byte pages");
static_assert(kCBNumPages == 1536u, "c_0 must contain 1536 64-byte pages");
static_assert(kTotalBytes == 196608u, "64x64x48 input must be 196608 bytes");
static_assert((kTotalBytes % 4u) == 0u,
              "byte pattern must fit an integer number of 32-bit host words");

[[nodiscard]] uint8_t pattern_byte(uint64_t offset) {
    // Deterministic per-byte hash keyed by absolute row-major byte offset.
    uint32_t v = static_cast<uint32_t>(offset);
    v *= 0x9E3779B1u;
    v ^= v >> 16u;
    v *= 0x85EBCA6Bu;
    v ^= v >> 13u;
    v *= 0xC2B2AE35u;
    v ^= v >> 16u;
    return static_cast<uint8_t>(v & 0xFFu);
}

[[nodiscard]] uint32_t ensure_32bit_device_addr(const std::shared_ptr<distributed::MeshBuffer>& buffer,
                                                const char* name) {
    const uint64_t address = static_cast<uint64_t>(buffer->address());
    if (address > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error(std::string(name) + " device address does not fit 32-bit runtime args: 0x" +
                                 std::to_string(address));
    }
    return static_cast<uint32_t>(address);
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path kernel_path =
            "/workspace/kernels/dataflow/ttsim_brisc3d_probe.cpp";
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--kernel" && i + 1 < argc) {
                kernel_path = argv[++i];
            } else if (arg == "--help" || arg == "-h") {
                std::cout << "usage: ttsim_brisc3d_verify [--kernel PATH]\n";
                return 0;
            } else {
                throw std::runtime_error("unknown argument: " + arg);
            }
        }
        if (!std::filesystem::is_regular_file(kernel_path)) {
            throw std::runtime_error("probe kernel not found: " + kernel_path.string());
        }

        const auto host_start = std::chrono::steady_clock::now();

        // Deterministic byte pattern in the DRAM input buffer. Store it in
        // 32-bit words so the same MeshBuffer API used by the Halo verifier
        // is exercised for both write and readback.
        std::vector<uint32_t> input_words(kTotalBytes / sizeof(uint32_t));
        std::vector<uint32_t> output_words(kTotalBytes / sizeof(uint32_t), kOutputSentinel);
        auto* input_bytes = reinterpret_cast<uint8_t*>(input_words.data());
        for (uint32_t offset = 0u; offset < kTotalBytes; ++offset) {
            input_bytes[offset] = pattern_byte(offset);
        }

        auto mesh_device = distributed::MeshDevice::create_unit_mesh(0);
        auto& cq = mesh_device->mesh_command_queue(0);

        // Each 1536-byte row shard is one DRAM page. The 64 global input rows
        // (left and right 32-pixel halves) therefore occupy 128 pages in
        // exact row-major order.
        distributed::DeviceLocalBufferConfig dram_config{
            .page_size = kRowBytes,
            .buffer_type = BufferType::DRAM};
        distributed::ReplicatedBufferConfig buffer_config{.size = kTotalBytes};
        auto input_buffer = distributed::MeshBuffer::create(
            buffer_config, dram_config, mesh_device.get());
        auto output_buffer = distributed::MeshBuffer::create(
            buffer_config, dram_config, mesh_device.get());
        const uint32_t input_addr = ensure_32bit_device_addr(input_buffer, "input");
        const uint32_t output_addr = ensure_32bit_device_addr(output_buffer, "output");

        distributed::EnqueueWriteMeshBuffer(cq, input_buffer, input_words, true);
        distributed::EnqueueWriteMeshBuffer(cq, output_buffer, output_words, true);

        Program program = CreateProgram(*mesh_device);
        const CoreRange all_cores({0u, 0u}, {kGridX - 1u, kGridY - 1u});

        CircularBufferConfig c0_config(
            kCBytes, {{static_cast<uint8_t>(CBIndex::c_0), tt::DataFormat::Float16_b}});
        c0_config.set_page_size(static_cast<uint8_t>(CBIndex::c_0), kCBPageSize);
        CreateCircularBuffer(program, all_cores, c0_config);

        KernelHandle kernel = CreateKernel(
            program,
            kernel_path,
            all_cores,
            DataMovementConfig{
                .processor = DataMovementProcessor::RISCV_0,
                .noc = NOC::RISCV_0_default});

        for (uint32_t cy = 0u; cy < kGridY; ++cy) {
            for (uint32_t cx = 0u; cx < kGridX; ++cx) {
                std::vector<uint32_t> args(13u, 0u);
                args[0] = static_cast<uint32_t>(CBIndex::c_0);
                args[1] = cx;
                args[2] = cy;
                args[3] = kGridX;
                args[4] = kGridY;
                args[5] = kCoreW;
                args[6] = kCoreH;
                args[7] = kStripH;
                args[8] = kNumberOfStrips;
                args[9] = kInputWidth;
                args[10] = kInputHeight;
                args[11] = input_addr;
                args[12] = output_addr;
                SetRuntimeArgs(program, kernel, CoreCoord{cx, cy}, args);
            }
        }

        distributed::MeshWorkload workload;
        const auto device_range = distributed::MeshCoordinateRange(mesh_device->shape());
        workload.add_program(device_range, std::move(program));
        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);

        distributed::EnqueueReadMeshBuffer(cq, output_words, output_buffer, true);

        std::array<uint64_t, kGridCores> core_mismatches{};
        uint64_t mismatches = 0u;
        uint64_t bytes_checked = 0u;
        uint64_t row_shards_checked = 0u;
        const auto* output_bytes = reinterpret_cast<const uint8_t*>(output_words.data());

        if (output_words.size() * sizeof(uint32_t) != kTotalBytes) {
            throw std::runtime_error("output readback size mismatch");
        }

        // Walk every core's exact 32-row shard at its global 48 B/px offset.
        for (uint32_t cy = 0u; cy < kGridY; ++cy) {
            for (uint32_t cx = 0u; cx < kGridX; ++cx) {
                const uint32_t core_index = cy * kGridX + cx;
                for (uint32_t row = 0u; row < kStripH; ++row) {
                    const uint32_t global_row = cy * kCoreH + row;
                    const uint64_t row_base =
                        static_cast<uint64_t>(global_row) * kInputRowPitch +
                        static_cast<uint64_t>(cx) * kRowBytes;
                    ++row_shards_checked;
                    for (uint32_t col_byte = 0u; col_byte < kRowBytes; ++col_byte) {
                        const uint64_t offset = row_base + col_byte;
                        const uint8_t expected_input = input_bytes[offset];
                        const uint8_t expected_pattern = pattern_byte(offset);
                        const uint8_t got = output_bytes[offset];
                        ++bytes_checked;
                        if (expected_input != expected_pattern) {
                            throw std::runtime_error("host input pattern mismatch at byte offset " +
                                                     std::to_string(offset));
                        }
                        if (got != expected_input) {
                            ++mismatches;
                            ++core_mismatches[core_index];
                            if (mismatches <= kMaxReportedMismatches) {
                                const uint32_t pixel_in_row = col_byte / kBytesPerPixel;
                                const uint32_t byte_in_pixel = col_byte % kBytesPerPixel;
                                std::cerr << "mismatch core=(" << cx << ',' << cy << ") row=" << row
                                          << " global_core_row=" << global_row
                                          << " local_byte=" << col_byte
                                          << " pixel_x=" << (cx * kCoreW + pixel_in_row)
                                          << " pixel_y=" << global_row
                                          << " byte_in_pixel=" << byte_in_pixel
                                          << " offset=" << offset
                                          << " expected=0x" << std::hex
                                          << static_cast<uint32_t>(expected_input)
                                          << " got=0x" << static_cast<uint32_t>(got) << std::dec
                                          << '\n';
                            }
                        }
                    }
                }
            }
        }

        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - host_start).count();
        std::cout << "ttsim BRISC 48 B/px probe: grid=" << kGridX << 'x' << kGridY
                  << " core=" << kCoreW << 'x' << kCoreH << " strip_h=" << kStripH
                  << " input=" << kInputWidth << 'x' << kInputHeight
                  << " number_of_strips=" << kNumberOfStrips << '\n';
        std::cout << "c_0=" << kCBytes << " B pages=" << kCBNumPages
                  << " page_size=" << kCBPageSize << " B; shard=" << kStripBytes
                  << " B split into " << kStripH << " x " << kRowBytes << "-byte rows\n";
        std::cout << "DRAM input=0x" << std::hex << input_addr << " output=0x" << output_addr
                  << std::dec << " bytes=" << kTotalBytes
                  << " page_size=" << kRowBytes << " B\n";
        std::cout << "row_shards_checked=" << row_shards_checked
                  << " bytes_checked=" << bytes_checked
                  << " core_mismatches=[" << core_mismatches[0] << ',' << core_mismatches[1]
                  << ',' << core_mismatches[2] << ',' << core_mismatches[3] << ']'
                  << " mismatches=" << mismatches
                  << " host_elapsed_ms=" << std::fixed << std::setprecision(3) << elapsed_ms << '\n';

        mesh_device->close();
        if (mismatches == 0u) {
            std::cout << "PASS: 48 B/px BRISC nonzero-strip ttsim probe (byte-identical)\n";
            return 0;
        }
        std::cerr << "FAILED: 48 B/px BRISC nonzero-strip ttsim probe\n";
        return 1;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 2;
    }
}
