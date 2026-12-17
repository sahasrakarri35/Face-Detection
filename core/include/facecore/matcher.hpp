#pragma once
#include <vector>

#include "facecore/types.hpp"

namespace facecore {

// Cosine similarity; 0 if either vector has zero norm.
float cosine(const Embedding& a, const Embedding& b);

// Best-scoring stored embedding; "Unknown" if below threshold or gallery empty.
Match best_match(const Embedding& probe, const std::vector<StoredEmbedding>& gallery,
                 float threshold);

}  // namespace facecore
