#include "frame_stream.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>

namespace edge_vla {

namespace {

bool read_ppm_header(std::ifstream& ifs,
                     std::uint32_t& out_width,
                     std::uint32_t& out_height,
                     std::uint32_t& out_maxval) {
    auto skip_ws_and_comments = [&]() {
        while (ifs.good()) {
            const int ch = ifs.peek();
            if (ch == '#') {
                std::string dummy;
                std::getline(ifs, dummy);
            } else if (std::isspace(ch) != 0) {
                ifs.get();
            } else {
                break;
            }
        }
    };

    std::string magic;
    ifs >> magic;
    if (magic != "P6") {
        return false;
    }
    skip_ws_and_comments();
    ifs >> out_width;
    skip_ws_and_comments();
    ifs >> out_height;
    skip_ws_and_comments();
    ifs >> out_maxval;
    if (!ifs.good() || out_maxval != 255U) {
        return false;
    }
    ifs.get();  // Consume single whitespace delimiter before binary payload.
    return ifs.good();
}

}  // namespace

bool StaticFrameRingBuffer::initialize(std::size_t capacity,
                                       std::uint32_t width,
                                       std::uint32_t height,
                                       std::uint32_t channels) {
    if (capacity == 0 || width == 0 || height == 0 || channels == 0) {
        return false;
    }

    const std::size_t pixel_count =
        static_cast<std::size_t>(width) * height * channels;
    slots_.clear();
    slots_.resize(capacity);
    for (FrameSlot& slot : slots_) {
        slot.width = width;
        slot.height = height;
        slot.channels = channels;
        slot.pixels.assign(pixel_count, 0.0F);
    }

    head_ = 0;
    count_ = 0;
    width_ = width;
    height_ = height;
    channels_ = channels;
    return true;
}

bool StaticFrameRingBuffer::push_rgb_u8(std::uint64_t frame_index,
                                        double timestamp_ms,
                                        const std::uint8_t* rgb_data,
                                        std::size_t byte_count) {
    if (slots_.empty() || rgb_data == nullptr) {
        return false;
    }
    const std::size_t expected_bytes =
        static_cast<std::size_t>(width_) * height_ * channels_;
    if (byte_count != expected_bytes) {
        return false;
    }

    FrameSlot& target = slots_[head_];
    target.frame_index = frame_index;
    target.timestamp_ms = timestamp_ms;
    constexpr float kInv255 = 1.0F / 255.0F;
    for (std::size_t i = 0; i < expected_bytes; ++i) {
        target.pixels[i] = static_cast<float>(rgb_data[i]) * kInv255;
    }

    head_ = (head_ + 1) % slots_.size();
    if (count_ < slots_.size()) {
        ++count_;
    }
    return true;
}

const FrameSlot* StaticFrameRingBuffer::get_recent(std::size_t age) const {
    if (age >= count_ || slots_.empty()) {
        return nullptr;
    }
    const std::size_t cap = slots_.size();
    const std::size_t idx = (head_ + cap - 1 - age) % cap;
    return &slots_[idx];
}

bool FrameStreamLoader::open(const std::filesystem::path& stream_dir,
                             std::uint32_t expected_width,
                             std::uint32_t expected_height) {
    files_.clear();
    cursor_ = 0;
    width_ = expected_width;
    height_ = expected_height;
    last_error_.clear();

    if (!std::filesystem::exists(stream_dir) ||
        !std::filesystem::is_directory(stream_dir)) {
        last_error_ = "Stream directory does not exist: " + stream_dir.string();
        return false;
    }

    for (const auto& entry : std::filesystem::directory_iterator(stream_dir)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const auto ext = entry.path().extension().string();
        if (ext == ".ppm" || ext == ".rgb") {
            files_.push_back(entry.path());
        }
    }
    std::sort(files_.begin(), files_.end());

    if (files_.empty()) {
        last_error_ = "No .ppm or .rgb frames found in: " + stream_dir.string();
        return false;
    }

    scratch_bytes_.assign(
        static_cast<std::size_t>(width_) * height_ * 3U, 0U);
    return true;
}

bool FrameStreamLoader::read_next(StaticFrameRingBuffer& ring_buffer, double fps) {
    if (!has_next()) {
        last_error_ = "End of stream reached";
        return false;
    }

    const std::filesystem::path& path = files_[cursor_];
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        last_error_ = "Failed to open frame: " + path.string();
        return false;
    }

    const std::size_t expected_bytes =
        static_cast<std::size_t>(width_) * height_ * 3U;
    if (scratch_bytes_.size() != expected_bytes) {
        scratch_bytes_.assign(expected_bytes, 0U);
    }

    if (path.extension() == ".ppm") {
        std::uint32_t w = 0;
        std::uint32_t h = 0;
        std::uint32_t maxval = 0;
        if (!read_ppm_header(ifs, w, h, maxval) || w != width_ || h != height_) {
            last_error_ = "Invalid PPM header or geometry mismatch: " + path.string();
            return false;
        }
    }

    ifs.read(reinterpret_cast<char*>(scratch_bytes_.data()),
             static_cast<std::streamsize>(expected_bytes));
    if (static_cast<std::size_t>(ifs.gcount()) != expected_bytes) {
        last_error_ = "Truncated frame payload: " + path.string();
        return false;
    }

    const double timestamp_ms =
        (fps > 0.0) ? (static_cast<double>(cursor_) * 1000.0 / fps) : 0.0;
    if (!ring_buffer.push_rgb_u8(
            cursor_, timestamp_ms, scratch_bytes_.data(), expected_bytes)) {
        last_error_ = "Ring buffer rejected frame: " + path.string();
        return false;
    }

    ++cursor_;
    return true;
}

}  // namespace edge_vla
