#pragma once

#include <chrono>

namespace bfs {

class Timer {
  public:
    using Clock = std::chrono::steady_clock;

    void start() { start_ = Clock::now(); }

    double elapsed_ms() const {
        auto now = Clock::now();
        return std::chrono::duration<double, std::milli>(now - start_).count();
    }

  private:
    Clock::time_point start_ = Clock::now();
};

} // namespace bfs
