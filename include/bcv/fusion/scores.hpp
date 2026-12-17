#pragma once

namespace bcv {

// Per-frame evidence handed to the state machine. Scores are 0..1 unless noted; rates are
// events per period. Defaults describe a present, clearly visible, active person.
struct Scores {
    bool present = true;       // a tracked person is in view
    bool quality_ok = true;    // image quality and keypoint confidence are good enough
    bool eyes_visible = true;  // eye closure could be measured this frame
    float eyes_closed = 0.0f;  // instantaneous eye closure, 0 open .. 1 closed
    float motion = 1.0f;       // body motion, 1 = at or above the active reference
    float hand_activity = 1.0f;
    float perclos = 0.0f;              // fraction of the last 60 s with eyes >= 80% closed
    float yawns_per_10min = 0.0f;
    float nods_per_min = 0.0f;
    float long_blinks_per_min = 0.0f;
    float microsleeps_per_min = 0.0f;  // closures longer than the microsleep threshold
    float slump = 0.0f;                // trunk / neck collapse versus baseline, 1 = at threshold
    float head_down = 0.0f;            // fraction of the window with the head pitched down
};

}  // namespace bcv
