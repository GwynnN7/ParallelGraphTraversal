#pragma once

#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace bfs {

class CsvWriter {
  public:
    explicit CsvWriter(const std::string& path, bool append = false) : out_(path, append ? (std::ios::out | std::ios::app) : std::ios::out) {
        if (!out_.is_open()) {
            throw std::runtime_error("Cannot open CSV file for writing: " + path);
        }
    }

    void write_row(const std::vector<std::string>& cols) {
        for (size_t i = 0; i < cols.size(); ++i) {
            if (i > 0) {
                out_ << ',';
            }
            out_ << cols[i];
        }
        out_ << '\n';
        out_.flush();
    }

  private:
    std::ofstream out_;
};

} // namespace bfs
