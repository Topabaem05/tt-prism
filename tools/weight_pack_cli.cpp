#include "hyrender/weight_packer.hpp"

#include <cstddef>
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

void usage() {
    std::cerr << "usage: hyrender_pack_weights --input weights.f32 --output weights.bfp8 --tile-count N\n"
              << "       hyrender_pack_weights --default-reference --output weights.bfp8\n";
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

void write_bytes(const std::filesystem::path& path, std::span<const uint8_t> data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("unable to open output: " + path.string());
    }
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    if (!out) {
        throw std::runtime_error("unable to write output: " + path.string());
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path input_path;
        std::filesystem::path output_path;
        uint32_t tile_count = 0;
        bool default_reference = false;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) {
                    throw std::runtime_error("missing value for " + arg);
                }
                return argv[++i];
            };
            if (arg == "--input") {
                input_path = next();
            } else if (arg == "--output") {
                output_path = next();
            } else if (arg == "--tile-count") {
                tile_count = static_cast<uint32_t>(std::stoul(next()));
            } else if (arg == "--default-reference") {
                default_reference = true;
            } else if (arg == "--help" || arg == "-h") {
                usage();
                return 0;
            } else {
                throw std::runtime_error("unknown argument: " + arg);
            }
        }

        if (output_path.empty()) {
            usage();
            return 2;
        }

        std::vector<float> weights;
        if (default_reference) {
            weights = hyrender::make_reference_model_weights();
            tile_count = hyrender::kReferenceModelTiles;
        } else {
            if (input_path.empty() || tile_count == 0) {
                usage();
                return 2;
            }
            const auto raw = read_bytes(input_path);
            const size_t expected = static_cast<size_t>(tile_count) * hyrender::kBfp8TileElements * sizeof(float);
            if (raw.size() != expected) {
                throw std::runtime_error("input has " + std::to_string(raw.size()) +
                                         " bytes; expected " + std::to_string(expected));
            }
            weights.resize(static_cast<size_t>(tile_count) * hyrender::kBfp8TileElements);
            std::memcpy(weights.data(), raw.data(), raw.size());
        }

        const auto packed = hyrender::pack_bfp8_b_tiles(weights, tile_count);
        write_bytes(output_path, packed);
        std::cout << "packed " << tile_count << " BFP8_b tile(s): " << packed.size()
                  << " bytes -> " << output_path << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}

