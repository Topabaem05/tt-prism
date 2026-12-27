// Host parity harness for the 168-tile reference model.  A 1x1 core of
// 32x32 pixels keeps the test small and feeds the exact same shade32 / aux16
// bytes to HyRenderEngine::render_frame_3d; a Python gate compares the dumped
// R11G11B10 words and FP16 hidden state with shade_numpy_full168.

#include "hyrender/gbuffer_contract.hpp"
#include "hyrender/hyrender_engine.hpp"
#include "hyrender/weight_packer.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<uint8_t> read_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("unable to open " + path.string());
    }
    const auto size = in.tellg();
    if (size < 0) {
        throw std::runtime_error("unable to stat " + path.string());
    }
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> data(static_cast<size_t>(size));
    if (!data.empty() && !in.read(reinterpret_cast<char*>(data.data()), size)) {
        throw std::runtime_error("unable to read " + path.string());
    }
    return data;
}

template <typename T>
void write_vector(const std::filesystem::path& path, const std::vector<T>& data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("unable to open " + path.string());
    }
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(T)));
    if (!out) {
        throw std::runtime_error("unable to write " + path.string());
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path shade_path;
        std::filesystem::path aux_path;
        std::filesystem::path weights_path;
        std::filesystem::path rgb_out;
        std::filesystem::path hidden_out;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto next = [&]() -> std::filesystem::path { return argv[++i]; };
            if (arg == "--shade") {
                shade_path = next();
            } else if (arg == "--aux") {
                aux_path = next();
            } else if (arg == "--weights") {
                weights_path = next();
            } else if (arg == "--rgb-out") {
                rgb_out = next();
            } else if (arg == "--hidden-out") {
                hidden_out = next();
            } else {
                throw std::runtime_error("unknown argument: " + arg);
            }
        }
        if (shade_path.empty() || weights_path.empty() || rgb_out.empty() ||
            hidden_out.empty()) {
            throw std::runtime_error(
                "usage: test_m1_full168_reference --shade f --aux f --weights f "
                "--rgb-out f --hidden-out f");
        }
        const hyrender::RenderProfile profile{
            1u, 1u, 32u, 32u, 32u, 4u,
            static_cast<uint32_t>(hyrender::kL1CbBudgetBytes),
            static_cast<uint32_t>(hyrender::kWormholeL1Bytes)};
        hyrender::HyRenderEngine engine(profile);
        const auto weights = read_bytes(weights_path);
        engine.upload_weights_bfp8(weights);
        const auto shade = read_bytes(shade_path);
        std::vector<uint8_t> aux;
        if (!aux_path.empty()) {
            aux = read_bytes(aux_path);
        }
        if (shade.size() != engine.required_input_bytes()) {
            throw std::runtime_error("shade size mismatch");
        }
        if (!aux.empty() && aux.size() != engine.required_aux_bytes()) {
            throw std::runtime_error("aux size mismatch");
        }
        std::vector<uint32_t> rgb(engine.required_output_words());
        std::vector<uint16_t> hidden(engine.required_hidden_words());
        engine.render_frame_3d(
            std::span<const uint8_t>(shade.data(), shade.size()),
            aux.empty() ? std::span<const uint8_t>{}
                        : std::span<const uint8_t>(aux.data(), aux.size()),
            std::span<uint32_t>(rgb.data(), rgb.size()),
            std::span<uint16_t>(hidden.data(), hidden.size()));
        write_vector(rgb_out, rgb);
        write_vector(hidden_out, hidden);
        std::cout << "PASS: full168 reference dump rgb_words=" << rgb.size()
                  << " hidden_words=" << hidden.size() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
