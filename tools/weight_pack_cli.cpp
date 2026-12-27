#include "hyrender/weight_packer.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void usage() {
    std::cerr << "usage: hyrender_pack_weights --input weights.f32 --output weights.bfp8 --tile-count N\n"
              << "       hyrender_pack_weights --default-reference --output weights.bfp8\n"
              << "       hyrender_pack_weights --preset smoke3|full168 --output weights.bfp8\n"
              << "       hyrender_pack_weights --from-reparam-npz <path> --output weights.bfp8\n";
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
        std::string preset;
        std::filesystem::path reparam_npz;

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
            } else if (arg == "--preset") {
                preset = next();
            } else if (arg == "--from-reparam-npz") {
                reparam_npz = next();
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
        if (!reparam_npz.empty()) {
            if (output_path.empty()) {
                throw std::runtime_error("--from-reparam-npz requires --output");
            }
            // The RepVGG export lives in golden_py.model_reparam (PyTorch
            // optional).  Delegate NPZ loading to the dev Python helper and
            // read back the canonical 182,784-byte BFP8_b blob.
            const std::filesystem::path tmp_packed =
                std::filesystem::temp_directory_path() /
                ("hyrender_full168_" + std::to_string(static_cast<unsigned long long>(
                    std::hash<std::string>{}(reparam_npz.string()))) + ".bfp8");
            const std::string command =
                "PYTHONPATH=. python3 -m golden_py.model_reparam --export-npz \"" +
                reparam_npz.string() + "\" \"" + tmp_packed.string() + "\"";
            if (std::system(command.c_str()) != 0) {
                throw std::runtime_error("reparam NPZ export failed");
            }
            const auto packed = read_bytes(tmp_packed);
            std::filesystem::remove(tmp_packed);
            if (packed.size() != static_cast<size_t>(hyrender::kFullModelPackedBytes)) {
                throw std::runtime_error("reparam export produced unexpected byte count");
            }
            write_bytes(output_path, packed);
            std::cout << "packed full168 weights from " << reparam_npz
                      << ": " << packed.size() << " bytes -> " << output_path << '\n';
            return 0;
        } else if (!preset.empty()) {
            if (preset == "smoke3") {
                weights = hyrender::make_reference_model_weights();
                tile_count = hyrender::kReferenceModelTiles;
            } else if (preset == "full168") {
                weights = hyrender::make_full168_reference_weights();
                tile_count = hyrender::kFullModelTiles;
            } else {
                throw std::runtime_error("unknown --preset: " + preset);
            }
        } else if (default_reference) {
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

