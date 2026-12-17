#pragma once
#include <string>
#include <vector>

#include "facecore/types.hpp"

namespace facecore {

class PeopleStore {
 public:
  virtual ~PeopleStore() = default;
  virtual int64_t add(const std::string& name, const std::vector<Embedding>& embs) = 0;
  virtual std::vector<Person> list() = 0;
  virtual bool remove(int64_t id) = 0;
  virtual std::vector<StoredEmbedding> all_embeddings() = 0;
};

}  // namespace facecore
