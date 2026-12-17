#include "facecore/sqlite_store.hpp"

#include <cstring>
#include <filesystem>
#include <stdexcept>

#include <sqlite3.h>

namespace facecore {

namespace {

// Finalizes a prepared statement on scope exit.
struct Stmt {
  Stmt(sqlite3* db, const char* sql) : db(db) {
    if (sqlite3_prepare_v2(db, sql, -1, &s, nullptr) != SQLITE_OK) {
      throw std::runtime_error(std::string("sqlite prepare: ") + sqlite3_errmsg(db));
    }
  }
  ~Stmt() { sqlite3_finalize(s); }
  Stmt(const Stmt&) = delete;
  Stmt& operator=(const Stmt&) = delete;

  int step() {
    int rc = sqlite3_step(s);
    if (rc != SQLITE_ROW && rc != SQLITE_DONE) {
      throw std::runtime_error(std::string("sqlite step: ") + sqlite3_errmsg(db));
    }
    return rc;
  }

  sqlite3* db;
  sqlite3_stmt* s = nullptr;
};

std::string column_text(sqlite3_stmt* s, int col) {
  auto p = reinterpret_cast<const char*>(sqlite3_column_text(s, col));
  return p ? std::string(p, size_t(sqlite3_column_bytes(s, col))) : std::string();
}

}  // namespace

SqliteStore::SqliteStore(const std::string& path) {
  if (path != ":memory:") {
    auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
  }
  if (sqlite3_open(path.c_str(), &db_) != SQLITE_OK) {
    std::string msg = db_ ? sqlite3_errmsg(db_) : "out of memory";
    sqlite3_close(db_);
    throw std::runtime_error("cannot open database " + path + ": " + msg);
  }
  exec("PRAGMA foreign_keys = ON");
  exec(
      "CREATE TABLE IF NOT EXISTS people ("
      "  id INTEGER PRIMARY KEY,"
      "  name TEXT NOT NULL)");
  exec(
      "CREATE TABLE IF NOT EXISTS embeddings ("
      "  id INTEGER PRIMARY KEY,"
      "  person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,"
      "  vec BLOB NOT NULL)");
}

SqliteStore::~SqliteStore() { sqlite3_close(db_); }

void SqliteStore::exec(const char* sql) {
  char* err = nullptr;
  if (sqlite3_exec(db_, sql, nullptr, nullptr, &err) != SQLITE_OK) {
    std::string msg = err ? err : "unknown error";
    sqlite3_free(err);
    throw std::runtime_error("sqlite: " + msg);
  }
}

int64_t SqliteStore::add(const std::string& name, const std::vector<Embedding>& embs) {
  exec("BEGIN");
  try {
    Stmt person(db_, "INSERT INTO people(name) VALUES (?)");
    sqlite3_bind_text(person.s, 1, name.data(), int(name.size()), SQLITE_TRANSIENT);
    person.step();
    const int64_t id = sqlite3_last_insert_rowid(db_);

    Stmt emb(db_, "INSERT INTO embeddings(person_id, vec) VALUES (?, ?)");
    for (const auto& v : embs) {
      sqlite3_reset(emb.s);
      sqlite3_bind_int64(emb.s, 1, id);
      // float32 in host byte order (little-endian on every supported target).
      sqlite3_bind_blob(emb.s, 2, v.data(), int(v.size() * sizeof(float)), SQLITE_TRANSIENT);
      emb.step();
    }
    exec("COMMIT");
    return id;
  } catch (...) {
    exec("ROLLBACK");
    throw;
  }
}

std::vector<Person> SqliteStore::list() {
  Stmt q(db_,
         "SELECT p.id, p.name, COUNT(e.id) FROM people p "
         "LEFT JOIN embeddings e ON e.person_id = p.id "
         "GROUP BY p.id ORDER BY p.id");
  std::vector<Person> out;
  while (q.step() == SQLITE_ROW) {
    out.push_back({sqlite3_column_int64(q.s, 0), column_text(q.s, 1), sqlite3_column_int(q.s, 2)});
  }
  return out;
}

bool SqliteStore::remove(int64_t id) {
  Stmt q(db_, "DELETE FROM people WHERE id = ?");
  sqlite3_bind_int64(q.s, 1, id);
  q.step();
  return sqlite3_changes(db_) > 0;
}

std::vector<StoredEmbedding> SqliteStore::all_embeddings() {
  Stmt q(db_,
         "SELECT e.person_id, p.name, e.vec FROM embeddings e "
         "JOIN people p ON p.id = e.person_id ORDER BY e.id");
  std::vector<StoredEmbedding> out;
  while (q.step() == SQLITE_ROW) {
    const int bytes = sqlite3_column_bytes(q.s, 2);
    Embedding vec(size_t(bytes) / sizeof(float));
    if (bytes > 0) std::memcpy(vec.data(), sqlite3_column_blob(q.s, 2), vec.size() * sizeof(float));
    out.push_back({sqlite3_column_int64(q.s, 0), column_text(q.s, 1), std::move(vec)});
  }
  return out;
}

}  // namespace facecore
