#include <bcv/features/body.hpp>
#include <bcv/features/extract.hpp>
#include <bcv/features/face.hpp>
#include <bcv/features/geometry.hpp>

#include <span>

namespace bcv {

namespace {

std::span<const Keypoint> range(const PoseFrame& p, std::size_t begin, std::size_t n) {
    return std::span<const Keypoint>(p.kp).subspan(begin, n);
}

std::optional<float> torso_length(const PoseFrame& p, float min_score) {
    const auto& k = p.kp;
    const Keypoint &ls = k[wb::kLeftShoulder], &rs = k[wb::kRightShoulder];
    const Keypoint &lh = k[wb::kLeftHip], &rh = k[wb::kRightHip];
    if (geom::all_usable({&ls, &rs, &lh, &rh}, min_score)) {
        const float t = geom::dist(geom::mid(ls, rs), geom::mid(lh, rh));
        if (t > geom::kEps) return t;
    }
    if (geom::all_usable({&ls, &rs}, min_score)) {
        // Hips are often out of a desk webcam's view; a torso is roughly 1.4 shoulder widths.
        const float sw = geom::dist(ls, rs);
        if (sw > geom::kEps) return 1.4f * sw;
    }
    return std::nullopt;
}

std::optional<float> motion_over(const PoseFrame& cur, const PoseFrame& prev, std::size_t begin,
                                 std::size_t n, float min_score) {
    const auto torso = torso_length(cur, min_score);
    if (!torso) return std::nullopt;
    return motion_energy(range(prev, begin, n), range(cur, begin, n), cur.ts_ms - prev.ts_ms,
                         *torso, min_score);
}

}  // namespace

Features extract_features(const PoseFrame& p, const PoseFrame* prev, float min_score) {
    const auto& k = p.kp;
    Features f;
    f.ts_ms = p.ts_ms;

    const auto ear_a = eye_aspect_ratio(range(p, wb::kEyeA, 6).first<6>(), min_score);
    const auto ear_b = eye_aspect_ratio(range(p, wb::kEyeB, 6).first<6>(), min_score);
    if (ear_a && ear_b) {
        f.ear = (*ear_a + *ear_b) * 0.5f;
    } else {
        f.ear = ear_a ? ear_a : ear_b;
    }
    f.mar = mouth_aspect_ratio(range(p, wb::kInnerMouth, 8).first<8>(), min_score);

    const Keypoint &ls = k[wb::kLeftShoulder], &rs = k[wb::kRightShoulder];
    f.trunk_deg = trunk_angle_deg(ls, rs, k[wb::kLeftHip], k[wb::kRightHip], min_score);
    f.roll_deg = shoulder_roll_deg(ls, rs, min_score);
    f.head_down =
        head_down_ratio(k[wb::kNose], k[wb::kLeftEar], k[wb::kRightEar], ls, rs, min_score);
    f.neck = neck_ratio(k[wb::kLeftEar], k[wb::kRightEar], ls, rs, min_score);
    f.hand_face = hand_to_point_ratio(k[wb::kChin], k[wb::kLeftWrist], k[wb::kRightWrist], ls, rs,
                                      min_score);
    f.upper_body_visible = geom::all_usable({&k[wb::kNose], &ls, &rs}, min_score);

    if (prev != nullptr) {
        f.motion = motion_over(p, *prev, 0, wb::kBodyCount, min_score);
        // Wrists (9, 10) plus both hands (91..132).
        const auto wrists = motion_over(p, *prev, wb::kLeftWrist, 2, min_score);
        const auto hands = motion_over(p, *prev, wb::kLeftHandBegin, 42, min_score);
        if (wrists && hands) {
            f.hand_motion = (*wrists * 2.0f + *hands * 42.0f) / 44.0f;
        } else {
            f.hand_motion = wrists ? wrists : hands;
        }
    }
    return f;
}

}  // namespace bcv
