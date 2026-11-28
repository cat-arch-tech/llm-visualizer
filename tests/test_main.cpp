// SPDX-License-Identifier: AGPL-3.0-or-later

#include "test_harness.hpp"

#include <iostream>
#include <string>
#include <string_view>

int main(int argc, char** argv) {
    std::string filter_suite;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg.starts_with("--suite=")) {
            filter_suite = std::string(arg.substr(8));
        }
    }

    int passed = 0;
    int failed = 0;

    for (const auto& tc : mv::test::registry()) {
        if (!filter_suite.empty() && tc.suite != filter_suite) {
            continue;
        }
        try {
            tc.fn();
            std::cout << "[ PASS ] " << tc.suite << "." << tc.name << "\n";
            ++passed;
        } catch (const std::exception& ex) {
            std::cerr << "[ FAIL ] " << tc.suite << "." << tc.name << "\n"
                      << "         " << ex.what() << "\n";
            ++failed;
        } catch (...) {
            std::cerr << "[ FAIL ] " << tc.suite << "." << tc.name
                      << " (unknown exception)\n";
            ++failed;
        }
    }

    if (passed == 0 && failed == 0) {
        std::cerr << "No matching tests executed for filter '" << filter_suite << "'\n";
        return 1;
    }

    std::cout << "Summary: " << passed << " passed, " << failed << " failed.\n";
    return failed == 0 ? 0 : 1;
}
