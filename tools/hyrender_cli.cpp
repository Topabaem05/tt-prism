#include "hyrender/gbuffer_contract.hpp"
#include "hyrender/hyrender_engine.hpp"
#include "hyrender/l1_memory_map.hpp"
#include "hyrender/weight_packer.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void usage() {
    std::cerr
        << "usage: hyrender_cli --profile <SimMicro|WormholeN150|BlackholeP150|BlackholeP150Full120>\n"
        << "                    --input frame.bin --weights weights.bfp8\n"
        << "                    [--rgb-out rgb.bin] [--hidden-out hidden.bin]\n"
        << "                    [--frames N] [--print-sizes]\n"
        << "       hyrender_cli --write-default-weights weights.bfp8\n";
}

std::vector<uint8_t> read_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("unable to open input: " + path.string());
    }
    const auto size = in.tellg();
    if (size < 0) {
        throw std::runtime_error("unable to stat input: " + path.string());
    }
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> data(static_cast<size_t>(size));
    if (!data.empty() && !in.read(reinterpret_cast<char*>(data.data()), size)) {
        throw std::runtime_error("unable to read input: " + path.string());
    }
    return data;
}

template <typename T>
void write_vector(const std::filesystem::path& path, const std::vector<T>& data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("unable to open output: " + path.string());
    }
    if (!data.empty()) {
        out.write(reinterpret_cast<const char*>(data.data()),
                  static_cast<std::streamsize>(data.size() * sizeof(T)));
    }
    if (!out) {
        throw std::runtime_error("unable to write output: " + path.string());
    }
}

hyrender::RenderProfile select_profile(const std::string& name) {
    if (name == "SimMicro") {
        return hyrender::profile_sim_micro();
    }
    if (name == "WormholeN150") {
        return hyrender::profile_wormhole_n150();
    }
    if (name == "BlackholeP150") {
        return hyrender::profile_blackhole_p150();
    }
    if (name == "BlackholeP150Full120") {
        return hyrender::profile_blackhole_p150_full120();
    }
    throw std::runtime_error("unknown profile: " + name);
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string profile_name = "SimMicro";
        std::filesystem::path input_path;
        std::filesystem::path weights_path;
        std::filesystem::path rgb_path;
        std::filesystem::path hidden_path;
        std::filesystem::path write_default_weights;
        uint32_t frames = 1;
        bool print_sizes = false;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) {
                    throw std::runtime_error("missing value for " + arg);
                }
                return argv[++i];
            };
            if (arg == "--profile") {
                profile_name = next();
            } else if (arg == "--input") {
                input_path = next();
            } else if (arg == "--weights") {
                weights_path = next();
            } else if (arg == "--rgb-out") {
                rgb_path = next();
            } else if (arg == "--hidden-out") {
                hidden_path = next();
            } else if (arg == "--write-default-weights") {
                write_default_weights = next();
            } else if (arg == "--frames") {
                frames = static_cast<uint32_t>(std::stoul(next()));
            } else if (arg == "--print-sizes") {
                print_sizes = true;
            } else if (arg == "--help" || arg == "-h") {
                usage();
                return 0;
            } else {
                throw std::runtime_error("unknown argument: " + arg);
            }
        }

        if (!write_default_weights.empty()) {
            const auto packed = hyrender::pack_reference_model_weights();
            write_vector(write_default_weights, packed);
            std::cout << "wrote default reference weights: " << packed.size()
                      << " bytes -> " << write_default_weights << '\n';
            if (input_path.empty()) {
                return 0;
            }
        }

        const auto profile = select_profile(profile_name);
        hyrender::HyRenderEngine engine(profile);
        if (print_sizes) {
            std::cout << "profile=" << profile_name << " input_bytes=" << engine.required_input_bytes()
                      << " output_words=" << engine.required_output_words()
                      << " hidden_words=" << engine.required_hidden_words()
                      << " l1_cb_bytes_per_core=" << engine.total_l1_cb_bytes_per_core() << '\n';
        }
        if (input_path.empty()) {
            return 0;
        }
        if (weights_path.empty()) {
            throw std::runtime_error("--weights is required to render a frame");
        }
        if (frames == 0) {
            throw std::runtime_error("--frames must be at least 1");
        }

        const auto input = read_bytes(input_path);
        if (input.size() != engine.required_input_bytes()) {
            throw std::runtime_error("input size mismatch: got " + std::to_string(input.size()) +
                                     ", expected " + std::to_string(engine.required_input_bytes()));
        }
        const auto weights = read_bytes(weights_path);
        engine.upload_weights_bfp8(weights);

        std::vector<uint32_t> rgb(engine.required_output_words());
        std::vector<uint16_t> hidden(engine.required_hidden_words());
        for (uint32_t frame = 0; frame < frames; ++frame) {
            engine.render_frame(std::span<const uint8_t>(input.data(), input.size()),
                                std::span<uint32_t>(rgb.data(), rgb.size()),
                                std::span<uint16_t>(hidden.data(), hidden.size()));
        }

        if (!rgb_path.empty()) {
            write_vector(rgb_path, rgb);
        }
        if (!hidden_path.empty()) {
            write_vector(hidden_path, hidden);
        }
        std::cout << "rendered profile=" << profile_name << " frames=" << frames
                  << " rgb_words=" << rgb.size() << " hidden_words=" << hidden.size()
                  << " l1_cb_bytes_per_core=" << engine.total_l1_cb_bytes_per_core() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}

