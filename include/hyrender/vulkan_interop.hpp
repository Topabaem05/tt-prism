#pragma once

#include <cstddef>

namespace hyrender {

class HostPinnedBuffer {
public:
    explicit HostPinnedBuffer(std::size_t bytes, std::size_t alignment = 64);
    ~HostPinnedBuffer();

    HostPinnedBuffer(HostPinnedBuffer&& other) noexcept;
    HostPinnedBuffer& operator=(HostPinnedBuffer&& other) noexcept;
    HostPinnedBuffer(const HostPinnedBuffer&) = delete;
    HostPinnedBuffer& operator=(const HostPinnedBuffer&) = delete;

    [[nodiscard]] void* data() noexcept { return data_; }
    [[nodiscard]] const void* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] bool pinned() const noexcept { return pinned_; }
    [[nodiscard]] int dmabuf_fd() const noexcept { return fd_; }

    static HostPinnedBuffer import_dmabuf(int fd, std::size_t bytes);

private:
    struct ImportTag {};
    HostPinnedBuffer(ImportTag, void* mapped, std::size_t bytes, int fd) noexcept;
    void release() noexcept;

    void* data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t alignment_ = 64;
    bool pinned_ = false;
    bool mapped_ = false;
    int fd_ = -1;
};

} // namespace hyrender

