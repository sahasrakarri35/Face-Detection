#pragma once

#include <bcv/pipeline.hpp>

#include <fstream>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <string>

namespace bcv {

class SinkError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// One JSON object per line:
// {"ts_ms":..,"track_id":..,"from":"alert","state":"slumped","label":"..","metrics":{..}}
std::string to_json_line(const Event& e);

class JsonlSink {
public:
    explicit JsonlSink(std::ostream& out) : out_(&out) {}
    // Opens (appends to) a file. Throws SinkError if it cannot be opened for writing.
    static JsonlSink open(const std::string& path);

    void write(const Event& e);

private:
    JsonlSink(std::unique_ptr<std::ofstream> file);
    std::unique_ptr<std::ofstream> file_;
    std::ostream* out_;
};

}  // namespace bcv
