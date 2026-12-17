#include <bcv/core/types.hpp>

namespace bcv {

const char* to_string(State s) {
    switch (s) {
        case State::Unknown:
            return "unknown";
        case State::Absent:
            return "absent";
        case State::Alert:
            return "alert";
        case State::Inactive:
            return "inactive";
        case State::Slumped:
            return "slumped";
        case State::Drowsy:
            return "drowsy";
        case State::Asleep:
            return "asleep";
    }
    return "unknown";
}

}  // namespace bcv
