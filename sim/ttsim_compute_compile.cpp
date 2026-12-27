// JIT-compile/run smoke test for the production TRISC compute kernel with zero
// microbatches.  This forces the TT-Metal RISC-V compiler to build every TRISC
// code path (unpack/math/pack) without requiring full neural pipeline buffers.

#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/data_formats/data_format.hpp>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tt;
using namespace tt::tt_metal;

int main(int argc, char** argv) {
    try {
        std::filesystem::path kernel_path =
            "/workspace/kernels/compute/trisc_neural_shade_sr.cpp";
        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--kernel" && i + 1 < argc) {
                kernel_path = argv[++i];
            }
        }
        if (!std::filesystem::is_regular_file(kernel_path)) {
            throw std::runtime_error("compute kernel not found: " + kernel_path.string());
        }

        auto mesh_device = distributed::MeshDevice::create_unit_mesh(0);
        auto& cq = mesh_device->mesh_command_queue(0);
        distributed::MeshWorkload workload;
        const auto device_range = distributed::MeshCoordinateRange(mesh_device->shape());
        Program program = CreateProgram(*mesh_device);
        const CoreCoord core = {0u, 0u};

        auto cb = [&](uint32_t index, uint32_t bytes, uint32_t page_size, tt::DataFormat fmt) {
            CircularBufferConfig cfg(bytes, {{static_cast<uint8_t>(index), fmt}});
            cfg.set_page_size(static_cast<uint8_t>(index), page_size);
            CreateCircularBuffer(program, core, cfg);
        };
        cb(CBIndex::c_0, 4096u, 2048u, tt::DataFormat::Float16_b);
        cb(CBIndex::c_2, 1088u, 1088u, tt::DataFormat::Bfp8_b);
        cb(CBIndex::c_16, 2048u, 2048u, tt::DataFormat::Float16_b);
        cb(CBIndex::c_17, 2048u, 2048u, tt::DataFormat::Float16_b);
        cb(CBIndex::c_24, 2048u, 2048u, tt::DataFormat::Float16_b);
        cb(CBIndex::c_25, 2048u, 2048u, tt::DataFormat::Float16_b);

        KernelHandle kernel = CreateKernel(
            program, kernel_path, core,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi4});
        SetRuntimeArgs(program, kernel, core,
                       std::vector<uint32_t>{0u, 1u, 6u, 9u, 0u, 0u, 0u, 0x3f800000u});

        workload.add_program(device_range, std::move(program));
        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);
        mesh_device->close();
        std::cout << "PASS: production TRISC compute kernel JIT compiled and returned\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
