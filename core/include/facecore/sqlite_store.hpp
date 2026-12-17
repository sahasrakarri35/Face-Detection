#pragma once
#include <string>

#include "facecore/people_store.hpp"

struct sqlite3;

namespace facecore {

// PeopleStore backed by SQLite. Path may be ":memory:". Not thread-safe;
// FaceEngine serializes access.
class SqliteStore : public PeopleStore {
 public:
  explicit SqliteStore(const std::string& path);
  ~SqliteStore() override;
  SqliteStore(const SqliteStore&) = delete;
  SqliteStore& operator=(const SqliteStore&) = delete;

  int64_t add(const std::string& name, const std::vector<Embedding>& embs) override;
  std::vector<Person> list() override;
  bool remove(int64_t id) override;
  std::vector<StoredEmbedding> all_embeddings() override;

 private:
  void exec(const char* sql);
  sqlite3* db_ = nullptr;
};

}  // namespace facecore
