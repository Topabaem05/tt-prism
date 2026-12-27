// Real TT-Metal 0.85 + ttsim verification of the tt-hyrender Halo protocol.
//
// - Opens the simulator-backed Blackhole mesh device with the same TT-Metal
//   binary path used for silicon.
// - Configures the eight tt-hyrender circular buffers on a 4x4 SimMicro grid
//   and creates the four Halo semaphores plus a probe strip barrier.
// - Launches kernels/dataflow/ttsim_halo_probe.cpp, which executes the shared
//   noc_halo_protocol.hpp two-phase exchange for num_frames x S strips, where
//   S = core_h / 32 and core row cy processes strip (step + cy) % S.
// - Reads back twelve corner/edge/interior samples per core per strip from DRAM
//   and compares them against the clamp-to-edge global reference on the CPU.

#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/data_formats/data_format.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tt;
using namespace tt::tt_metal;

namespace {

constexpr uint32_t kGridX = 4u;
constexpr uint32_t kGridY = 4u;
constexpr uint32_t kGridCores = kGridX * kGridY;
constexpr uint32_t kDefaultCoreW = 64u;
constexpr uint32_t kLegacyMaxL1Width = 160u;
constexpr uint32_t kStripH = 32u;
constexpr uint32_t kStickBytes = 64u;
constexpr uint32_t kOutputPageBytes = 64u;
constexpr uint32_t kSamplesPerCoreStrip = 12u;

constexpr uint32_t kL1BlackholeBytes = 1536u * 1024u;
constexpr uint32_t kL1WormholeBytes = 1464u * 1024u;
constexpr uint32_t kDefaultL1BudgetKib = 1260u;
constexpr uint32_t kDefaultL1BudgetBytes = kDefaultL1BudgetKib * 1024u;

struct CbSpec {
    const char* name;
    uint32_t index;
    uint32_t bytes;
    uint32_t page_size;
    tt::DataFormat format;
};

[[nodiscard]] uint32_t cb_layout_width(uint32_t core_w, bool max_l1) {
    // The legacy max-L1 profile keeps the 160-wide P150 CB allocation while
    // the Halo compute geometry remains the default 64-wide SimMicro grid.
    // For geometries wider than 160, the CB width follows core_w so c_8 and
    // the strip buffers cover the actual Halo geometry.
    return max_l1 ? std::max(core_w, kLegacyMaxL1Width) : core_w;
}

[[nodiscard]] std::array<CbSpec, 8> make_cb_specs(uint32_t core_w,
                                                 uint32_t strip_h,
                                                 bool max_l1) {
    const uint32_t w = cb_layout_width(core_w, max_l1);
    const uint32_t h = strip_h;
    return {{
        {"c_0", 0u, w * h * 32u * 2u, 2048u, tt::DataFormat::Float16_b},
        {"c_1", 1u, 8192u, 2048u, tt::DataFormat::Float16_b},
        {"c_2", 2u, 304640u, 1088u, tt::DataFormat::Bfp8_b},
        {"c_8", 8u, (w + 2u) * (h + 2u) * 64u, 64u, tt::DataFormat::Float16_b},
        {"c_16", 16u, 65536u, 2048u, tt::DataFormat::Float16_b},
        {"c_17", 17u, 65536u, 2048u, tt::DataFormat::Float16_b},
        {"c_24", 24u, w * h * 16u, 2048u, tt::DataFormat::Float16_b},
        {"c_25", 25u, w * h * 16u, 2048u, tt::DataFormat::Float16_b},
    }};
}

[[nodiscard]] uint32_t pixel_value(uint32_t frame, uint32_t gx, uint32_t gy) {
    return (frame * 0x9E3779B1u) ^ (gy * 0x85EBCA6Bu) ^ (gx * 0xC2B2AE35u) ^ 0x12345678u;
}

[[nodiscard]] uint32_t reference_sample(uint32_t frame,
                                        uint32_t core_gx,
                                        uint32_t core_gy,
                                        uint32_t strip,
                                        uint32_t sample_index,
                                        uint32_t core_w,
                                        uint32_t core_h,
                                        uint32_t total_width,
                                        uint32_t total_height) {
    constexpr uint32_t rows[kSamplesPerCoreStrip] = {
        0u, 0u, kStripH + 1u, kStripH + 1u,
        0u, kStripH + 1u, kStripH / 2u, kStripH / 2u,
        kStripH / 2u, 1u, kStripH, 1u};
    const uint32_t cols[kSamplesPerCoreStrip] = {
        0u, core_w + 1u, 0u, core_w + 1u,
        core_w / 2u, core_w / 2u, 0u, core_w + 1u,
        core_w / 2u, 1u, core_w, core_w + 1u};
    int32_t gx = static_cast<int32_t>(core_gx * core_w) + static_cast<int32_t>(cols[sample_index]) - 1;
    int32_t gy = static_cast<int32_t>(core_gy * core_h + strip * kStripH) +
                 static_cast<int32_t>(rows[sample_index]) - 1;
    if (gx < 0) {
        gx = 0;
    }
    if (gy < 0) {
        gy = 0;
    }
    if (gx >= static_cast<int32_t>(total_width)) {
        gx = static_cast<int32_t>(total_width) - 1;
    }
    if (gy >= static_cast<int32_t>(total_height)) {
        gy = static_cast<int32_t>(total_height) - 1;
    }
    return pixel_value(frame, static_cast<uint32_t>(gx), static_cast<uint32_t>(gy));
}

void write_json(const std::filesystem::path& path,
                uint32_t frames,
                uint32_t core_w,
                uint32_t core_h,
                const std::vector<uint32_t>& words,
                uint64_t samples_checked,
                uint64_t mismatches,
                bool max_l1,
                const std::array<CbSpec, 8>& cb_specs,
                uint32_t l1_total,
                uint32_t l1_budget_bytes,
                uint32_t l1_capacity_bytes,
                uint32_t cb_width,
                double host_elapsed_ms) {
    if (path.empty()) {
        return;
    }
    const char* sim_path = std::getenv("TT_METAL_SIMULATOR");
    const char* runtime_root = std::getenv("TT_METAL_RUNTIME_ROOT");
    const uint32_t num_strips = core_h / kStripH;
    const uint32_t total_width = kGridX * core_w;
    const uint32_t total_height = kGridY * core_h;
    const uint32_t strips_total = frames * num_strips;
    uint32_t seeded_rows = 0u;
    for (uint32_t cy = 0u; cy < kGridY; ++cy) {
        if ((cy % num_strips) != 0u) {
            ++seeded_rows;
        }
    }
    const uint64_t horizontal_msgs_per_frame =
        2ull * (kGridX - 1u) * kGridY * (kStripH * num_strips + (num_strips - 1u));
    const uint64_t seed_msgs_per_frame = 2ull * (kGridX - 1u) * seeded_rows;
    const uint64_t vertical_msgs_per_frame = 2ull * kGridX * (kGridY - 1u);
    const uint64_t messages_per_frame =
        horizontal_msgs_per_frame + seed_msgs_per_frame + vertical_msgs_per_frame;
    const uint64_t bytes_per_frame =
        (horizontal_msgs_per_frame + seed_msgs_per_frame) * kStickBytes +
        vertical_msgs_per_frame * (core_w + 2u) * kStickBytes;

    const bool legacy_max_l1 = max_l1 && cb_width <= kLegacyMaxL1Width;
    const bool p150_geometry = (core_w == 192u && core_h == 96u);
    const bool p150_budget = l1_budget_bytes > kDefaultL1BudgetBytes;
    const std::string profile = legacy_max_l1
                                    ? "SimMicro_Halo_P150_CB_Allocation"
                                    : (p150_geometry
                                           ? (max_l1 ? "P150Full120_Halo_CB_Allocation"
                                                     : "P150Full120_Halo")
                                           : (max_l1 ? "SimMicro_Halo_P150_CB_Allocation"
                                                     : "SimMicro"));
    const std::string l1_profile =
        (legacy_max_l1 || max_l1 || p150_geometry || p150_budget) ? "BlackholeP150"
                                                                   : "SimMicro";
    const std::string halo_geometry_profile =
        p150_geometry ? "P150Full120" : (core_w == kDefaultCoreW ? "SimMicro" : "custom");
    const std::string l1_profile_note =
        legacy_max_l1
            ? "full P150 CB allocation accepted; Halo compute geometry remains 4x4 SimMicro 64-wide"
            : (core_w == kDefaultCoreW && core_h == kStripH && !max_l1 && !p150_budget
                   ? "SimMicro 4x4 64-wide Halo geometry and CB allocation"
                   : (p150_geometry
                          ? "P150 Full120 geometry 192x96 with dynamic CB allocation; L1 budget " +
                                std::to_string(l1_budget_bytes / 1024u) +
                                " KiB within " +
                                std::to_string(l1_capacity_bytes / 1024u) + " KiB capacity"
                          : "Halo geometry " + std::to_string(kGridX) + "x" +
                                std::to_string(kGridY) + " core " + std::to_string(core_w) +
                                "x" + std::to_string(core_h) + "; CB layout width " +
                                std::to_string(cb_width) + "; L1 budget " +
                                std::to_string(l1_budget_bytes / 1024u) + " KiB"));
    const char* l1_capacity_profile =
        (l1_capacity_bytes == kL1BlackholeBytes) ? "BlackholeP150" : "WormholeN150";

    std::ofstream out(path, std::ios::trunc);
    if (!out) {
        throw std::runtime_error("unable to open JSON output: " + path.string());
    }
    out << "{\n"
        << "  \"backend\": \"ttsim\",\n"
        << "  \"tt_metal_version\": \"0.85.0\",\n"
        << "  \"tt_metal_simulator\": \"" << (sim_path ? sim_path : "") << "\",\n"
        << "  \"tt_metal_runtime_root\": \"" << (runtime_root ? runtime_root : "") << "\",\n"
        << "  \"profile\": \"" << profile << "\",\n"
        << "  \"l1_profile\": \"" << l1_profile << "\",\n"
        << "  \"halo_geometry_profile\": \"" << halo_geometry_profile << "\",\n"
        << "  \"l1_profile_note\": \"" << l1_profile_note << "\",\n"
        << "  \"halo_probe_mode\": \""
        << (num_strips == 1u ? "single-strip-per-core" : "cyclic-multi-strip") << "\",\n"
        << "  \"cyclic_phase\": \"strip=(step+core_gy)%strips_per_frame\",\n"
        << "  \"grid\": [" << kGridX << ", " << kGridY << "],\n"
        << "  \"core_shape\": [" << core_w << ", " << core_h << "],\n"
        << "  \"core_w\": " << core_w << ",\n"
        << "  \"core_h\": " << core_h << ",\n"
        << "  \"total_shape\": [" << total_width << ", " << total_height << "],\n"
        << "  \"strip_h\": " << kStripH << ",\n"
        << "  \"frames\": " << frames << ",\n"
        << "  \"strips_per_frame\": " << num_strips << ",\n"
        << "  \"strips_total\": " << strips_total << ",\n"
        << "  \"l1_cb_total_bytes\": " << l1_total << ",\n"
        << "  \"l1_cb_total_kib\": " << std::fixed << std::setprecision(3)
        << (static_cast<double>(l1_total) / 1024.0) << ",\n"
        << "  \"l1_wormhole_bytes\": " << kL1WormholeBytes << ",\n"
        << "  \"l1_blackhole_bytes\": " << kL1BlackholeBytes << ",\n"
        << "  \"l1_gate_budget_bytes\": " << l1_budget_bytes << ",\n"
        << "  \"l1_budget_kib\": " << (l1_budget_bytes / 1024u) << ",\n"
        << "  \"l1_capacity_bytes\": " << l1_capacity_bytes << ",\n"
        << "  \"l1_capacity_kib\": " << (l1_capacity_bytes / 1024u) << ",\n"
        << "  \"l1_capacity_profile\": \"" << l1_capacity_profile << "\",\n"
        << "  \"cb_layout_width\": " << cb_width << ",\n"
        << "  \"cb_buffers\": [\n";
    for (size_t i = 0; i < cb_specs.size(); ++i) {
        const auto& cb = cb_specs[i];
        const char* format_name = cb.format == tt::DataFormat::Bfp8_b ? "Bfp8_b" : "Float16_b";
        out << "    {\"id\": \"" << cb.name << "\", \"bytes\": " << cb.bytes
            << ", \"page_size\": " << cb.page_size << ", \"format\": \"" << format_name
            << "\"}" << (i + 1u == cb_specs.size() ? "\n" : ",\n");
    }
    out << "  ],\n"
        << "  \"semaphores\": [\"sem_north\", \"sem_south\", \"sem_east\", \"sem_west\", \"barrier_arrive\", \"barrier_release\"],\n"
        << "  \"noc_protocol\": \"cyclic two-phase orthogonal sweep; horizontal NoC1, vertical NoC0\",\n"
        << "  \"counted_traffic\": \"Halo payload writes only; semaphore atomics, barrier messages and 64B sample exports are excluded\",\n"
        << "  \"halo_payload_messages_per_frame\": " << messages_per_frame << ",\n"
        << "  \"halo_payload_bytes_per_frame\": " << bytes_per_frame << ",\n"
        << "  \"halo_payload_messages_expected\": " << (messages_per_frame * frames) << ",\n"
        << "  \"halo_payload_bytes_expected\": " << (bytes_per_frame * frames) << ",\n"
        << "  \"halo_samples_checked\": " << samples_checked << ",\n"
        << "  \"halo_mismatches\": " << mismatches << ",\n"
        << "  \"sample_words_per_page\": " << kSamplesPerCoreStrip << ",\n"
        << "  \"sample_page_padding_words_zeroed\": "
        << (kOutputPageBytes / sizeof(uint32_t) - kSamplesPerCoreStrip) << ",\n"
        << "  \"readback_words\": " << words.size() << ",\n"
        << "  \"host_elapsed_ms\": " << std::fixed << std::setprecision(3)
        << host_elapsed_ms << ",\n"
        << "  \"completed\": " << (mismatches == 0u ? "true" : "false") << "\n"
        << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        uint32_t frames = 1u;
        uint32_t core_h = kStripH;
        uint32_t core_w = kDefaultCoreW;
        uint32_t l1_budget_kib = kDefaultL1BudgetKib;
        bool max_l1 = false;
        std::filesystem::path kernel_path =
            "/workspace/kernels/dataflow/ttsim_halo_probe.cpp";
        std::filesystem::path json_path;
        std::filesystem::path raw_path;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) {
                    throw std::runtime_error("missing value for " + arg);
                }
                return argv[++i];
            };
            if (arg == "--frames") {
                frames = static_cast<uint32_t>(std::stoul(next()));
            } else if (arg == "--core-h") {
                core_h = static_cast<uint32_t>(std::stoul(next()));
            } else if (arg == "--core-w") {
                core_w = static_cast<uint32_t>(std::stoul(next()));
            } else if (arg == "--l1-budget-kib") {
                l1_budget_kib = static_cast<uint32_t>(std::stoul(next()));
            } else if (arg == "--kernel") {
                kernel_path = next();
            } else if (arg == "--json-out") {
                json_path = next();
            } else if (arg == "--raw-out") {
                raw_path = next();
            } else if (arg == "--max-l1-profile") {
                max_l1 = true;
            } else if (arg == "--help" || arg == "-h") {
                std::cout << "usage: ttsim_halo_verify [--frames N] [--core-h N] [--core-w N] "
                             "[--l1-budget-kib N] [--max-l1-profile] [--kernel PATH] "
                             "[--json-out FILE] [--raw-out FILE]\n";
                return 0;
            } else {
                throw std::runtime_error("unknown argument: " + arg);
            }
        }
        if (frames == 0u) {
            throw std::runtime_error("--frames must be >= 1");
        }
        if (core_h < kStripH || (core_h % kStripH) != 0u) {
            throw std::runtime_error("--core-h must be a positive multiple of 32");
        }
        if (core_w == 0u || (core_w % 32u) != 0u) {
            throw std::runtime_error("--core-w must be a positive multiple of 32");
        }
        if (l1_budget_kib == 0u) {
            throw std::runtime_error("--l1-budget-kib must be >= 1");
        }
        const uint64_t l1_budget_bytes64 =
            static_cast<uint64_t>(l1_budget_kib) * 1024u;
        if (l1_budget_bytes64 > kL1BlackholeBytes) {
            throw std::runtime_error(
                "--l1-budget-kib exceeds Blackhole/P150 L1 capacity (1536 KiB)");
        }
        const uint32_t l1_budget_bytes = static_cast<uint32_t>(l1_budget_bytes64);
        const uint32_t num_strips = core_h / kStripH;
        const uint32_t total_width = kGridX * core_w;
        const uint32_t total_height = kGridY * core_h;
        if (!std::filesystem::is_regular_file(kernel_path)) {
            throw std::runtime_error("kernel source not found: " + kernel_path.string());
        }

        const auto host_start = std::chrono::steady_clock::now();

        std::shared_ptr<distributed::MeshDevice> mesh_device =
            distributed::MeshDevice::create_unit_mesh(0);
        distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);
        distributed::MeshWorkload workload;
        distributed::MeshCoordinateRange device_range =
            distributed::MeshCoordinateRange(mesh_device->shape());
        Program program = CreateProgram(*mesh_device);

        const CoreRange all_cores({0u, 0u}, {kGridX - 1u, kGridY - 1u});

        const uint32_t cb_width = cb_layout_width(core_w, max_l1);
        const auto cb_specs = make_cb_specs(core_w, kStripH, max_l1);
        uint32_t l1_total = 0u;
        for (const auto& cb : cb_specs) {
            l1_total += cb.bytes;
        }
        const bool p150_capacity = max_l1 || l1_budget_bytes > kDefaultL1BudgetBytes;
        const uint32_t l1_capacity_bytes =
            p150_capacity ? kL1BlackholeBytes : kL1WormholeBytes;
        if (l1_budget_bytes > l1_capacity_bytes) {
            throw std::runtime_error("L1 circular-buffer budget exceeds L1 capacity");
        }
        if (l1_total > l1_budget_bytes) {
            throw std::runtime_error(
                "L1 circular-buffer budget exceeded: needs " + std::to_string(l1_total) +
                " B, budget is " + std::to_string(l1_budget_bytes) + " B (" +
                std::to_string(l1_budget_kib) + " KiB)");
        }
        if (l1_total > l1_capacity_bytes) {
            throw std::runtime_error(
                "L1 circular-buffer capacity exceeded: needs " + std::to_string(l1_total) +
                " B, capacity is " + std::to_string(l1_capacity_bytes) + " B");
        }

        // Exact SimMicro or BlackholeP150 L1 circular-buffer allocation.
        // c_8 uses 64-byte pages so the probe can reserve its padded strip.
        auto create_cb = [&](uint32_t index, uint32_t bytes, uint32_t page_size, tt::DataFormat format) {
            CircularBufferConfig config(bytes, {{static_cast<uint8_t>(index), format}});
            config.set_page_size(static_cast<uint8_t>(index), page_size);
            tt_metal::CreateCircularBuffer(program, all_cores, config);
        };
        for (const auto& cb : cb_specs) {
            create_cb(cb.index, cb.bytes, cb.page_size, cb.format);
        }

        const uint32_t sem_north = CreateSemaphore(program, all_cores, 0);
        const uint32_t sem_south = CreateSemaphore(program, all_cores, 0);
        const uint32_t sem_east = CreateSemaphore(program, all_cores, 0);
        const uint32_t sem_west = CreateSemaphore(program, all_cores, 0);
        const uint32_t barrier_arrive = CreateSemaphore(program, all_cores, 0);
        const uint32_t barrier_release = CreateSemaphore(program, all_cores, 0);

        KernelHandle kernel_id = CreateKernel(
            program,
            kernel_path,
            all_cores,
            tt_metal::DataMovementConfig{
                .processor = tt_metal::DataMovementProcessor::RISCV_1,
                .noc = tt_metal::NOC::RISCV_1_default});

        const uint64_t page_count =
            static_cast<uint64_t>(frames) * num_strips * kGridCores;
        const uint64_t output_bytes = page_count * kOutputPageBytes;
        distributed::DeviceLocalBufferConfig dram_config{
            .page_size = kOutputPageBytes,
            .buffer_type = tt_metal::BufferType::DRAM};
        distributed::ReplicatedBufferConfig buffer_config{.size = output_bytes};
        auto output_buffer = distributed::MeshBuffer::create(
            buffer_config, dram_config, mesh_device.get());
        const uint32_t output_addr = static_cast<uint32_t>(output_buffer->address());

        std::array<CoreCoord, kGridCores> physical{};
        for (uint32_t core = 0u; core < kGridCores; ++core) {
            const uint32_t cx = core % kGridX;
            const uint32_t cy = core / kGridX;
            physical[core] = mesh_device->worker_core_from_logical_core(CoreCoord{cx, cy});
        }

        for (uint32_t core = 0u; core < kGridCores; ++core) {
            const uint32_t cx = core % kGridX;
            const uint32_t cy = core / kGridX;
            const CoreCoord logical{cx, cy};
            const CoreCoord self = physical[core];
            const bool has_north = cy > 0u;
            const bool has_south = cy + 1u < kGridY;
            const bool has_east = cx + 1u < kGridX;
            const bool has_west = cx > 0u;
            uint32_t neighbor_mask = 0u;
            if (has_north) {
                neighbor_mask |= 0x1u;
            }
            if (has_south) {
                neighbor_mask |= 0x2u;
            }
            if (has_east) {
                neighbor_mask |= 0x4u;
            }
            if (has_west) {
                neighbor_mask |= 0x8u;
            }

            std::vector<uint32_t> args(64u, 0u);
            args[0] = static_cast<uint32_t>(CBIndex::c_8);
            args[1] = core_w;
            args[2] = kStripH;
            args[3] = neighbor_mask;
            args[4] = has_east ? physical[(cy * kGridX) + cx + 1u].x : self.x;
            args[5] = has_east ? physical[(cy * kGridX) + cx + 1u].y : self.y;
            args[6] = has_west ? physical[(cy * kGridX) + cx - 1u].x : self.x;
            args[7] = has_west ? physical[(cy * kGridX) + cx - 1u].y : self.y;
            args[8] = has_north ? physical[((cy - 1u) * kGridX) + cx].x : self.x;
            args[9] = has_north ? physical[((cy - 1u) * kGridX) + cx].y : self.y;
            args[10] = has_south ? physical[((cy + 1u) * kGridX) + cx].x : self.x;
            args[11] = has_south ? physical[((cy + 1u) * kGridX) + cx].y : self.y;
            args[12] = sem_north;
            args[13] = sem_south;
            args[14] = sem_east;
            args[15] = sem_west;
            args[16] = barrier_arrive;
            args[17] = barrier_release;
            args[18] = core;
            args[19] = cx;
            args[20] = cy;
            args[23] = frames;
            args[24] = num_strips;
            args[25] = core_h;
            args[26] = kGridX;
            args[27] = kGridY;
            args[28] = total_width;
            args[29] = total_height;
            args[30] = output_addr;
            args[31] = static_cast<uint32_t>(CBIndex::c_17);
            for (uint32_t i = 0u; i < kGridCores; ++i) {
                args[32u + 2u * i] = physical[i].x;
                args[33u + 2u * i] = physical[i].y;
            }
            SetRuntimeArgs(program, kernel_id, logical, args);
        }

        workload.add_program(device_range, std::move(program));
        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);

        std::vector<uint32_t> words;
        distributed::EnqueueReadMeshBuffer(cq, words, output_buffer, true);

        const uint64_t expected_words = page_count * (kOutputPageBytes / sizeof(uint32_t));
        uint64_t samples_checked = 0u;
        uint64_t mismatches = 0u;
        if (words.size() != expected_words) {
            std::cerr << "readback size mismatch: got " << words.size() << " words, expected "
                      << expected_words << '\n';
            ++mismatches;
        } else {
            for (uint32_t frame = 0u; frame < frames; ++frame) {
                for (uint32_t strip = 0u; strip < num_strips; ++strip) {
                    for (uint32_t core = 0u; core < kGridCores; ++core) {
                        const uint64_t page = (static_cast<uint64_t>(frame) * num_strips + strip) *
                                                  kGridCores +
                                              core;
                        const uint32_t cx = core % kGridX;
                        const uint32_t cy = core / kGridX;
                        for (uint32_t sample = 0u; sample < kSamplesPerCoreStrip; ++sample) {
                            const uint32_t expected =
                                reference_sample(frame, cx, cy, strip, sample, core_w,
                                                 core_h, total_width, total_height);
                            const uint32_t got = words[page * (kOutputPageBytes / sizeof(uint32_t)) + sample];
                            ++samples_checked;
                            if (got != expected) {
                                if (mismatches < 12u) {
                                    std::cerr << "Halo mismatch frame=" << frame << " strip=" << strip
                                              << " core=(" << cx << ',' << cy << ") sample=" << sample
                                              << " expected=0x" << std::hex << expected << " got=0x"
                                              << got << std::dec << '\n';
                                }
                                ++mismatches;
                            }
                        }
                    }
                }
            }
        }

        const double host_elapsed_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - host_start).count();
        write_json(json_path, frames, core_w, core_h, words, samples_checked, mismatches,
                   max_l1, cb_specs, l1_total, l1_budget_bytes, l1_capacity_bytes,
                   cb_width, host_elapsed_ms);
        if (!raw_path.empty()) {
            std::ofstream raw(raw_path, std::ios::binary | std::ios::trunc);
            if (!raw) {
                throw std::runtime_error("unable to open raw output: " + raw_path.string());
            }
            raw.write(reinterpret_cast<const char*>(words.data()),
                      static_cast<std::streamsize>(words.size() * sizeof(uint32_t)));
        }

        uint32_t seeded_rows = 0u;
        for (uint32_t cy = 0u; cy < kGridY; ++cy) {
            if ((cy % num_strips) != 0u) {
                ++seeded_rows;
            }
        }
        const uint64_t messages_per_frame =
            2ull * (kGridX - 1u) * kGridY * (kStripH * num_strips + (num_strips - 1u)) +
            2ull * (kGridX - 1u) * seeded_rows +
            2ull * kGridX * (kGridY - 1u);
        const uint64_t messages = messages_per_frame * frames;
        std::cout << "ttsim Halo probe: SimMicro 4x4, " << frames << " frame(s), "
                  << (frames * num_strips) << " strip(s), core=" << core_w << "x" << core_h
                  << ", L1 CB " << l1_total << " B/core (budget " << l1_budget_kib
                  << " KiB, capacity " << (l1_capacity_bytes / 1024u) << " KiB)"
                  << ((max_l1 || p150_capacity) ? " (BlackholeP150 L1 profile)"
                                               : " (SimMicro L1 profile)")
                  << '\n';
        std::cout << "halo_samples_checked=" << samples_checked << " mismatches=" << mismatches
                  << " halo_payload_messages=" << messages << '\n';
        mesh_device->close();
        if (mismatches == 0u) {
            std::cout << "PASS: ttsim Halo protocol\n";
            return 0;
        }
        std::cerr << "FAILED: ttsim Halo protocol\n";
        return 1;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 2;
    }
}
