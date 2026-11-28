// SPDX-License-Identifier: AGPL-3.0-or-later

#pragma once

#include <cmath>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace mv::test {

template <typename T>
void stream_value(std::ostream& os, const T& val) {
    if constexpr (std::is_enum_v<std::decay_t<T>>) {
        os << static_cast<std::underlying_type_t<std::decay_t<T>>>(val);
    } else {
        os << val;
    }
}

struct TestCase {
    std::string suite;
    std::string name;
    std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> cases;
    return cases;
}

struct Registrar {
    Registrar(const char* suite, const char* name, std::function<void()> fn) {
        registry().push_back(TestCase{suite, name, std::move(fn)});
    }
};

} // namespace mv::test

#define MV_TEST(suite_name, test_name)                                             \
    static void mv_test_##suite_name##_##test_name();                              \
    static ::mv::test::Registrar mv_reg_##suite_name##_##test_name(                \
        #suite_name, #test_name, &mv_test_##suite_name##_##test_name               \
    );                                                                             \
    static void mv_test_##suite_name##_##test_name()

#define MV_ASSERT_TRUE(expr)                                                       \
    do {                                                                           \
        if (!(expr)) {                                                             \
            std::ostringstream mv_oss_;                                            \
            mv_oss_ << __FILE__ << ":" << __LINE__ << ": MV_ASSERT_TRUE(" << #expr \
                    << ") failed";                                                 \
            throw std::runtime_error(mv_oss_.str());                               \
        }                                                                          \
    } while (false)

#define MV_ASSERT_FALSE(expr) MV_ASSERT_TRUE(!(expr))

#define MV_ASSERT_EQ(a, b)                                                         \
    do {                                                                           \
        const auto& mv_a_ = (a);                                                   \
        const auto& mv_b_ = (b);                                                   \
        if (!(mv_a_ == mv_b_)) {                                                   \
            std::ostringstream mv_oss_;                                            \
            mv_oss_ << __FILE__ << ":" << __LINE__ << ": MV_ASSERT_EQ(" << #a      \
                    << ", " << #b << ") failed: got [";                            \
            ::mv::test::stream_value(mv_oss_, mv_a_);                              \
            mv_oss_ << "] vs [";                                                   \
            ::mv::test::stream_value(mv_oss_, mv_b_);                              \
            mv_oss_ << "]";                                                        \
            throw std::runtime_error(mv_oss_.str());                               \
        }                                                                          \
    } while (false)

#define MV_ASSERT_NEAR(a, b, eps)                                                  \
    do {                                                                           \
        const double mv_da_ = static_cast<double>(a);                              \
        const double mv_db_ = static_cast<double>(b);                              \
        if (std::fabs(mv_da_ - mv_db_) > (eps)) {                                  \
            std::ostringstream mv_oss_;                                            \
            mv_oss_ << __FILE__ << ":" << __LINE__ << ": MV_ASSERT_NEAR(" << #a    \
                    << ", " << #b << ") failed: " << mv_da_ << " vs " << mv_db_;   \
            throw std::runtime_error(mv_oss_.str());                               \
        }                                                                          \
    } while (false)
