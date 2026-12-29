#pragma once

#include <iostream>
#include <stdexcept>
#include <string>

namespace test {

inline void check(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

struct Suite {
    int passed = 0;
    int failed = 0;

    template <typename Fn>
    void run(const std::string& name, Fn fn) {
        try {
            fn();
            std::cout << "[PASS] " << name << "\n";
            ++passed;
        } catch (const std::exception& e) {
            std::cerr << "[FAIL] " << name << " -> " << e.what() << "\n";
            ++failed;
        }
    }

    int summary() const {
        std::cout << "\nSummary: " << passed << " passed, " << failed << " failed\n";
        return failed == 0 ? 0 : 1;
    }
};

} // namespace test
