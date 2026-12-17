#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace bcv {

struct Keypoint {
    float x = 0.0f;
    float y = 0.0f;
    float score = 0.0f;
};

inline constexpr std::size_t kNumKeypoints = 133;

// One tracked person in one frame, keypoints in COCO-WholeBody order, pixel coordinates.
struct PoseFrame {
    std::int64_t ts_ms = 0;
    int track_id = -1;
    std::array<Keypoint, kNumKeypoints> kp{};
};

// Output states are named for what is measured, not for mood or character.
// Display labels ("sulking", "lazy") are mapped in config.
enum class State { Unknown, Absent, Alert, Inactive, Slumped, Drowsy, Asleep };

const char* to_string(State s);

// COCO-WholeBody indices.
namespace wb {
inline constexpr std::size_t kNose = 0;
inline constexpr std::size_t kLeftEye = 1;
inline constexpr std::size_t kRightEye = 2;
inline constexpr std::size_t kLeftEar = 3;
inline constexpr std::size_t kRightEar = 4;
inline constexpr std::size_t kLeftShoulder = 5;
inline constexpr std::size_t kRightShoulder = 6;
inline constexpr std::size_t kLeftElbow = 7;
inline constexpr std::size_t kRightElbow = 8;
inline constexpr std::size_t kLeftWrist = 9;
inline constexpr std::size_t kRightWrist = 10;
inline constexpr std::size_t kLeftHip = 11;
inline constexpr std::size_t kRightHip = 12;
inline constexpr std::size_t kBodyCount = 17;

// 68-point face (iBUG 300-W order) starts here.
inline constexpr std::size_t kFaceBegin = 23;
inline constexpr std::size_t face(std::size_t i68) { return kFaceBegin + i68; }
inline constexpr std::size_t kEyeA = face(36);        // 6 points: 36..41
inline constexpr std::size_t kEyeB = face(42);        // 6 points: 42..47
inline constexpr std::size_t kInnerMouth = face(60);  // 8 points: 60..67
inline constexpr std::size_t kChin = face(8);

inline constexpr std::size_t kLeftHandBegin = 91;    // 21 points
inline constexpr std::size_t kRightHandBegin = 112;  // 21 points
}  // namespace wb

}  // namespace bcv
