#pragma once

#include "hyrender/vulkan_interop.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace hyrender {

struct FrameView {
    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t frame_index = 0;
    std::span<const uint8_t> sticks_32b;
};

class IGBufferProducer {
public:
    virtual ~IGBufferProducer() = default;
    virtual FrameView produce(uint64_t frame_index) = 0;
};

class ReplayGBufferProducer final : public IGBufferProducer {
public:
    ReplayGBufferProducer(uint32_t width, uint32_t height, std::filesystem::path bin_path);
    static ReplayGBufferProducer from_frames(uint32_t width,
                                             uint32_t height,
                                             std::vector<std::vector<uint8_t>> frames);
    ~ReplayGBufferProducer() override;

    ReplayGBufferProducer(ReplayGBufferProducer&&) noexcept;
    ReplayGBufferProducer& operator=(ReplayGBufferProducer&&) noexcept;
    ReplayGBufferProducer(const ReplayGBufferProducer&) = delete;
    ReplayGBufferProducer& operator=(const ReplayGBufferProducer&) = delete;

    FrameView produce(uint64_t frame_index) override;
    [[nodiscard]] uint32_t frame_count() const noexcept { return frame_count_; }
    [[nodiscard]] uint32_t width() const noexcept { return width_; }
    [[nodiscard]] uint32_t height() const noexcept { return height_; }

private:
    ReplayGBufferProducer() = default;
    void validate_dimensions() const;

    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t frame_count_ = 0;
    std::filesystem::path path_;
    bool from_file_ = false;
    std::vector<std::vector<uint8_t>> frames_;
    std::vector<uint8_t> scratch_;
};

enum class InteropMode { HostPinned, DmaBufExternal };

class VulkanIGpuProducer final : public IGBufferProducer {
public:
    struct Config {
        uint32_t width = 0;
        uint32_t height = 0;
        InteropMode mode = InteropMode::HostPinned;
        uint32_t ring_frames = 2;
        int dmabuf_fd = -1;
    };

    using RenderCallback = std::function<std::size_t(uint64_t frame_index,
                                                     uint8_t* pinned,
                                                     std::size_t capacity)>;

    VulkanIGpuProducer(Config config, RenderCallback callback);
    ~VulkanIGpuProducer() override;

    FrameView produce(uint64_t frame_index) override;
    [[nodiscard]] void* host_pointer() const noexcept;
    [[nodiscard]] std::size_t host_buffer_bytes() const noexcept;
    [[nodiscard]] bool pinned() const noexcept;
    [[nodiscard]] InteropMode mode() const noexcept { return config_.mode; }

private:
    Config config_;
    RenderCallback callback_;
    std::unique_ptr<HostPinnedBuffer> buffer_;
    std::size_t frame_bytes_ = 0;
    uint64_t produced_frames_ = 0;
};

} // namespace hyrender

