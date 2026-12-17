#include <bcv/perception/simcc.hpp>

#include <algorithm>
#include <stdexcept>

namespace bcv {

std::vector<Keypoint> decode_simcc(std::span<const float> sx, std::span<const float> sy, int k,
                                   int wx, int wy, float split_ratio) {
    if (k <= 0 || wx <= 0 || wy <= 0 || split_ratio <= 0.0f ||
        sx.size() != static_cast<std::size_t>(k) * static_cast<std::size_t>(wx) ||
        sy.size() != static_cast<std::size_t>(k) * static_cast<std::size_t>(wy)) {
        throw std::invalid_argument("decode_simcc: output size does not match shape");
    }
    std::vector<Keypoint> out(static_cast<std::size_t>(k));
    for (int i = 0; i < k; ++i) {
        const auto rx = sx.subspan(static_cast<std::size_t>(i) * wx, static_cast<std::size_t>(wx));
        const auto ry = sy.subspan(static_cast<std::size_t>(i) * wy, static_cast<std::size_t>(wy));
        const auto mx = std::max_element(rx.begin(), rx.end());
        const auto my = std::max_element(ry.begin(), ry.end());
        out[static_cast<std::size_t>(i)] = {static_cast<float>(mx - rx.begin()) / split_ratio,
                                            static_cast<float>(my - ry.begin()) / split_ratio,
                                            std::max(0.0f, std::min(*mx, *my))};
    }
    return out;
}

}  // namespace bcv
