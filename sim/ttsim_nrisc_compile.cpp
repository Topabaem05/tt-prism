// JIT-compile smoke for the production NRISC cyclic Halo kernel.
// The zero-valued runtime argument vector selects the early-return guard
// (num_strips == 0), while the RISC-V toolchain still compiles the complete
// RISCV_1 source.

#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/execution/distributed.hpp>

#include <cstdint>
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
            "/workspace/kernels/dataflow/nrisc_noc_halo_sync.cpp";
        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--kernel" && i + 1 < argc) {
                kernel_path = argv[++i];
            }
        }
        if (!std::filesystem::is_regular_file(kernel_path)) {
            throw std::runtime_error("NRISC kernel not found: " + kernel_path.string());
        }
        auto mesh_device = distributed::MeshDevice::create_unit_mesh(0);
        auto& cq = mesh_device->mesh_command_queue(0);
        distributed::MeshWorkload workload;
        const auto device_range = distributed::MeshCoordinateRange(mesh_device->shape());
        Program program = CreateProgram(*mesh_device);
        const CoreCoord core = {0u, 0u};
        KernelHandle kernel = CreateKernel(
            program, kernel_path, core,
            DataMovementConfig{
                .processor = DataMovementProcessor::RISCV_1,
                .noc = NOC::RISCV_1_default});
        SetRuntimeArgs(program, kernel, core, std::vector<uint32_t>(22u, 0u));
        workload.add_program(device_range, std::move(program));
        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);
        mesh_device->close();
        std::cout << "PASS: production NRISC cyclic Halo kernel JIT compiled and returned\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
