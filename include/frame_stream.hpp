#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace edge_vla {

/// Fixed-dimension RGB/normalized float frame stored in a pre-allocated slot.
struct FrameSlot {
    std::uint64_t frame_index = 0;
    double timestamp_ms = 0.0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t channels = 3;
    std::vector<float> pixels;  // Normalized [0.0, 1.0], pre-allocated once.
};

/// Pre-allocated fixed-capacity ring buffer for deterministic frame streaming.
/// Performs zero heap allocations once initialize() completes.
class StaticFrameRingBuffer {
public:
    StaticFrameRingBuffer() = default;

    /// Allocate `capacity` frame slots upfront for `width x height x channels`.
    bool initialize(std::size_t capacity,
                    std::uint32_t width,
                    std::uint32_t height,
                    std::uint32_t channels = 3);

    /// Copy raw uint8 RGB bytes into the next slot (normalized to [0, 1]).
    /// Returns false if uninitialized or input size mismatches slot geometry.
    bool push_rgb_u8(std::uint64_t frame_index,
                     double timestamp_ms,
                     const std::uint8_t* rgb_data,
                     std::size_t byte_count);

    /// Read slot at logical offset `age` from newest (0 = latest, 1 = previous).
    const FrameSlot* get_recent(std::size_t age) const;

    std::size_t capacity() const noexcept { return slots_.size(); }
    std::size_t size() const noexcept { return count_; }
    std::uint32_t width() const noexcept { return width_; }
    std::uint32_t height() const noexcept { return height_; }
    std::uint32_t channels() const noexcept { return channels_; }
    bool is_initialized() const noexcept { return !slots_.empty(); }

private:
    std::vector<FrameSlot> slots_;
    std::size_t head_ = 0;
    std::size_t count_ = 0;
    std::uint32_t width_ = 0;
    std::uint32_t height_ = 0;
    std::uint32_t channels_ = 0;
};

/// Deterministic sequential frame loader for `.ppm` (P6) or raw `.rgb` frames.
class FrameStreamLoader {
public:
    /// Discover sorted frame files inside `stream_dir`.
    bool open(const std::filesystem::path& stream_dir,
              std::uint32_t expected_width,
              std::uint32_t expected_height);

    /// Read the next frame into `ring_buffer` without dynamic pixel reallocs.
    bool read_next(StaticFrameRingBuffer& ring_buffer, double fps = 30.0);

    bool has_next() const noexcept { return cursor_ < files_.size(); }
    std::size_t total_frames() const noexcept { return files_.size(); }
    std::size_t current_index() const noexcept { return cursor_; }
    const std::string& last_error() const noexcept { return last_error_; }

private:
    std::vector<std::filesystem::path> files_;
    std::vector<std::uint8_t> scratch_bytes_;  // Reused scratch buffer.
    std::size_t cursor_ = 0;
    std::uint32_t width_ = 0;
    std::uint32_t height_ = 0;
    std::string last_error_;
};

}  // namespace edge_vla
