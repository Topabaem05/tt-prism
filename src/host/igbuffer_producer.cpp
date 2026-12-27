#include "hyrender/gbuffer_contract.hpp"
#include "hyrender/igbuffer_producer.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace hyrender {

namespace {

constexpr uint32_t kHeaderBytes = 24;
constexpr uint32_t kFormatVersion = 1;

[[nodiscard]] uint32_t read_le32(const uint8_t* bytes) {
    return static_cast<uint32_t>(bytes[0]) |
           (static_cast<uint32_t>(bytes[1]) << 8u) |
           (static_cast<uint32_t>(bytes[2]) << 16u) |
           (static_cast<uint32_t>(bytes[3]) << 24u);
}

[[nodiscard]] uint64_t frame_bytes_for(uint32_t width, uint32_t height) {
    if (width == 0 || height == 0) {
        throw std::invalid_argument("ReplayGBufferProducer requires non-zero width and height");
    }
    const uint64_t pixels = static_cast<uint64_t>(width) * height;
    if (pixels > std::numeric_limits<uint64_t>::max() / kGBufferStickBytes) {
        throw std::invalid_argument("frame dimensions overflow");
    }
    return pixels * kGBufferStickBytes;
}

} // namespace

ReplayGBufferProducer::ReplayGBufferProducer(uint32_t width,
                                             uint32_t height,
                                             std::filesystem::path bin_path)
    : width_(width), height_(height), path_(std::move(bin_path)), from_file_(true) {
    validate_dimensions();
    std::ifstream in(path_, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("unable to open replay file: " + path_.string());
    }
    const auto file_size_signed = in.tellg();
    if (file_size_signed < static_cast<std::streamoff>(kHeaderBytes)) {
        throw std::runtime_error("replay file is shorter than its header: " + path_.string());
    }
    const uint64_t file_size = static_cast<uint64_t>(file_size_signed);
    in.seekg(0, std::ios::beg);
    std::array<uint8_t, kHeaderBytes> header{};
    if (!in.read(reinterpret_cast<char*>(header.data()), static_cast<std::streamsize>(header.size()))) {
        throw std::runtime_error("unable to read replay file header: " + path_.string());
    }
    if (std::memcmp(header.data(), "HGBR", 4) != 0) {
        throw std::runtime_error("invalid replay header magic: " + path_.string());
    }
    const uint32_t version = read_le32(header.data() + 4);
    const uint32_t header_width = read_le32(header.data() + 8);
    const uint32_t header_height = read_le32(header.data() + 12);
    frame_count_ = read_le32(header.data() + 16);
    const uint32_t reserved = read_le32(header.data() + 20);
    if (version != kFormatVersion) {
        throw std::runtime_error("unsupported replay header version: " + std::to_string(version));
    }
    if (reserved != 0u) {
        throw std::runtime_error("replay header reserved field must be zero");
    }
    if (header_width != width_ || header_height != height_) {
        throw std::runtime_error("replay header dimensions do not match producer dimensions");
    }
    if (frame_count_ == 0u) {
        throw std::runtime_error("replay file has zero frames");
    }
    const uint64_t frame_bytes = frame_bytes_for(width_, height_);
    if (frame_count_ > (std::numeric_limits<uint64_t>::max() - kHeaderBytes) / frame_bytes) {
        throw std::runtime_error("replay file frame count overflows the byte size");
    }
    const uint64_t expected_size = kHeaderBytes + frame_bytes * frame_count_;
    if (file_size != expected_size) {
        throw std::runtime_error("replay file size does not match its frame count: got " +
                                 std::to_string(file_size) + ", expected " + std::to_string(expected_size));
    }
    if (frame_bytes > static_cast<uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("replay frame is too large for this platform");
    }
}

ReplayGBufferProducer ReplayGBufferProducer::from_frames(uint32_t width,
                                                         uint32_t height,
                                                         std::vector<std::vector<uint8_t>> frames) {
    ReplayGBufferProducer producer;
    producer.width_ = width;
    producer.height_ = height;
    producer.from_file_ = false;
    producer.validate_dimensions();
    if (frames.empty()) {
        throw std::invalid_argument("ReplayGBufferProducer::from_frames requires at least one frame");
    }
    if (frames.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::invalid_argument("ReplayGBufferProducer::from_frames has too many frames");
    }
    const uint64_t expected = frame_bytes_for(width, height);
    for (const auto& frame : frames) {
        if (static_cast<uint64_t>(frame.size()) != expected) {
            throw std::invalid_argument("ReplayGBufferProducer::from_frames frame size mismatch");
        }
    }
    producer.frame_count_ = static_cast<uint32_t>(frames.size());
    producer.frames_ = std::move(frames);
    return producer;
}

ReplayGBufferProducer::~ReplayGBufferProducer() = default;
ReplayGBufferProducer::ReplayGBufferProducer(ReplayGBufferProducer&&) noexcept = default;
ReplayGBufferProducer& ReplayGBufferProducer::operator=(ReplayGBufferProducer&&) noexcept = default;

void ReplayGBufferProducer::validate_dimensions() const {
    (void)frame_bytes_for(width_, height_);
}

FrameView ReplayGBufferProducer::produce(uint64_t frame_index) {
    if (frame_count_ == 0u) {
        throw std::runtime_error("ReplayGBufferProducer has no frames");
    }
    const uint64_t index = frame_index % frame_count_;
    const uint64_t frame_bytes = frame_bytes_for(width_, height_);

    if (from_file_) {
        std::ifstream in(path_, std::ios::binary);
        if (!in) {
            throw std::runtime_error("unable to reopen replay file: " + path_.string());
        }
        scratch_.resize(static_cast<size_t>(frame_bytes));
        const uint64_t offset = kHeaderBytes + index * frame_bytes;
        in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        if (!in.read(reinterpret_cast<char*>(scratch_.data()), static_cast<std::streamsize>(frame_bytes))) {
            throw std::runtime_error("unable to read replay frame " + std::to_string(index));
        }
        return FrameView{width_, height_, frame_index,
                         std::span<const uint8_t>(scratch_.data(), scratch_.size())};
    }

    const auto& frame = frames_[static_cast<size_t>(index)];
    return FrameView{width_, height_, frame_index, std::span<const uint8_t>(frame.data(), frame.size())};
}

VulkanIGpuProducer::VulkanIGpuProducer(Config config, RenderCallback callback)
    : config_(config), callback_(std::move(callback)) {
    if (config_.width == 0 || config_.height == 0) {
        throw std::invalid_argument("VulkanIGpuProducer requires non-zero width and height");
    }
    if (config_.ring_frames == 0u) {
        throw std::invalid_argument("VulkanIGpuProducer requires at least one ring frame");
    }
    const uint64_t bytes = static_cast<uint64_t>(config_.width) * config_.height * kGBufferStickBytes;
    if (bytes > static_cast<uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::invalid_argument("VulkanIGpuProducer frame is too large for this platform");
    }
    frame_bytes_ = static_cast<std::size_t>(bytes);

    if (config_.mode == InteropMode::DmaBufExternal) {
        if (config_.dmabuf_fd < 0) {
            throw std::runtime_error("DmaBufExternal mode requires Config::dmabuf_fd");
        }
        buffer_ = std::make_unique<HostPinnedBuffer>(
            HostPinnedBuffer::import_dmabuf(config_.dmabuf_fd, frame_bytes_));
    } else {
        buffer_ = std::make_unique<HostPinnedBuffer>(frame_bytes_, 64);
    }
}

VulkanIGpuProducer::~VulkanIGpuProducer() = default;

FrameView VulkanIGpuProducer::produce(uint64_t frame_index) {
    if (!callback_) {
        throw std::runtime_error("VulkanIGpuProducer has no render callback");
    }
    if (buffer_ == nullptr) {
        throw std::runtime_error("VulkanIGpuProducer has no host buffer");
    }
    auto* bytes = static_cast<uint8_t*>(buffer_->data());
    const std::size_t written = callback_(frame_index, bytes, frame_bytes_);
    if (written != frame_bytes_) {
        throw std::runtime_error("VulkanIGpuProducer callback wrote " + std::to_string(written) +
                                 " bytes; expected " + std::to_string(frame_bytes_));
    }
    ++produced_frames_;
    return FrameView{config_.width, config_.height, frame_index,
                     std::span<const uint8_t>(bytes, frame_bytes_)};
}

void* VulkanIGpuProducer::host_pointer() const noexcept {
    return buffer_ == nullptr ? nullptr : buffer_->data();
}

std::size_t VulkanIGpuProducer::host_buffer_bytes() const noexcept {
    return buffer_ == nullptr ? 0u : buffer_->size();
}

bool VulkanIGpuProducer::pinned() const noexcept {
    return buffer_ != nullptr && buffer_->pinned();
}

} // namespace hyrender

