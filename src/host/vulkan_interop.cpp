#include "hyrender/vulkan_interop.hpp"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <system_error>

#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace hyrender {

HostPinnedBuffer::HostPinnedBuffer(std::size_t bytes, std::size_t alignment) : size_(bytes), alignment_(alignment) {
    if (bytes == 0) {
        throw std::invalid_argument("HostPinnedBuffer requires a non-zero byte count");
    }
    if (alignment < sizeof(void*) || (alignment & (alignment - 1u)) != 0u) {
        throw std::invalid_argument("HostPinnedBuffer alignment must be a power of two >= pointer size");
    }
#if defined(_WIN32)
    data_ = _aligned_malloc(bytes, alignment);
    if (data_ == nullptr) {
        throw std::runtime_error("unable to allocate aligned host buffer");
    }
#else
    void* ptr = nullptr;
    const int rc = posix_memalign(&ptr, alignment, bytes);
    if (rc != 0) {
        throw std::runtime_error("posix_memalign failed: " + std::string(std::strerror(rc)));
    }
    data_ = ptr;
    pinned_ = (mlock(data_, bytes) == 0);
#endif
}

HostPinnedBuffer::HostPinnedBuffer(ImportTag, void* mapped, std::size_t bytes, int fd) noexcept
    : data_(mapped), size_(bytes), alignment_(64), pinned_(false), mapped_(true), fd_(fd) {}

HostPinnedBuffer::~HostPinnedBuffer() { release(); }

void HostPinnedBuffer::release() noexcept {
    if (data_ == nullptr) {
        if (fd_ >= 0) {
#if !defined(_WIN32)
            ::close(fd_);
#endif
            fd_ = -1;
        }
        return;
    }
#if defined(_WIN32)
    _aligned_free(data_);
#else
    if (mapped_) {
        ::munmap(data_, size_);
    } else {
        if (pinned_) {
            (void)munlock(data_, size_);
        }
        std::free(data_);
    }
    if (fd_ >= 0) {
        ::close(fd_);
    }
#endif
    data_ = nullptr;
    size_ = 0;
    pinned_ = false;
    mapped_ = false;
    fd_ = -1;
}

HostPinnedBuffer::HostPinnedBuffer(HostPinnedBuffer&& other) noexcept
    : data_(other.data_),
      size_(other.size_),
      alignment_(other.alignment_),
      pinned_(other.pinned_),
      mapped_(other.mapped_),
      fd_(other.fd_) {
    other.data_ = nullptr;
    other.size_ = 0;
    other.pinned_ = false;
    other.mapped_ = false;
    other.fd_ = -1;
}

HostPinnedBuffer& HostPinnedBuffer::operator=(HostPinnedBuffer&& other) noexcept {
    if (this != &other) {
        release();
        data_ = other.data_;
        size_ = other.size_;
        alignment_ = other.alignment_;
        pinned_ = other.pinned_;
        mapped_ = other.mapped_;
        fd_ = other.fd_;
        other.data_ = nullptr;
        other.size_ = 0;
        other.pinned_ = false;
        other.mapped_ = false;
        other.fd_ = -1;
    }
    return *this;
}

HostPinnedBuffer HostPinnedBuffer::import_dmabuf(int fd, std::size_t bytes) {
#if defined(__linux__)
    if (fd < 0) {
        throw std::invalid_argument("import_dmabuf requires a valid file descriptor");
    }
    if (bytes == 0) {
        throw std::invalid_argument("import_dmabuf requires a non-zero byte count");
    }
    void* mapped = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mapped == MAP_FAILED) {
        throw std::system_error(errno, std::generic_category(), "mmap of DMA-BUF fd failed");
    }
    const int duplicate = ::dup(fd);
    if (duplicate < 0) {
        const int saved = errno;
        ::munmap(mapped, bytes);
        throw std::system_error(saved, std::generic_category(), "dup of DMA-BUF fd failed");
    }
    return HostPinnedBuffer(ImportTag{}, mapped, bytes, duplicate);
#else
    (void)fd;
    (void)bytes;
    throw std::runtime_error("DMA-BUF external memory is available only on Linux");
#endif
}

} // namespace hyrender

