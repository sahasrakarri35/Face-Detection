#include "facecore/matcher.hpp"

#include <algorithm>
#include <cmath>

namespace facecore {

namespace {
// Scores within this distance of the threshold count as reaching it, so a
// score that is the threshold up to float rounding is not rejected.
constexpr float kThresholdEpsilon = 1e-6f;
}  // namespace

float cosine(const Embedding& a, const Embedding& b) {
  const size_t n = std::min(a.size(), b.size());
  double dot = 0, na = 0, nb = 0;
  for (size_t i = 0; i < n; ++i) {
    dot += double(a[i]) * b[i];
    na += double(a[i]) * a[i];
    nb += double(b[i]) * b[i];
  }
  if (na == 0 || nb == 0) return 0.0f;
  return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

Match best_match(const Embedding& probe, const std::vector<StoredEmbedding>& gallery,
                 float threshold) {
  const StoredEmbedding* best = nullptr;
  float best_score = 0.0f;
  for (const auto& entry : gallery) {
    const float score = cosine(probe, entry.vec);
    if (!best || score > best_score) {
      best = &entry;
      best_score = score;
    }
  }
  if (best && best_score + kThresholdEpsilon >= threshold) {
    return {best->person_id, best->name, best_score};
  }
  return {-1, kUnknownName, best ? best_score : 0.0f};
}

}  // namespace facecore
