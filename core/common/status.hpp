// SPDX-License-Identifier: AGPL-3.0-or-later

#pragma once

#include "modelviz.h"

#include <string>
#include <string_view>
#include <utility>

namespace mv {

enum class StatusCode : int {
    Ok = MV_STATUS_OK,
    InvalidArgument = MV_STATUS_INVALID_ARGUMENT,
    IoError = MV_STATUS_IO_ERROR,
    OutOfRange = MV_STATUS_OUT_OF_RANGE,
    UnsupportedFormat = MV_STATUS_UNSUPPORTED_FORMAT,
    CorruptHeader = MV_STATUS_CORRUPT_HEADER,
    JsonError = MV_STATUS_JSON_ERROR,
    HttpError = MV_STATUS_HTTP_ERROR,
    NotFound = MV_STATUS_NOT_FOUND,
    OutOfMemory = MV_STATUS_OUT_OF_MEMORY,
    InternalError = MV_STATUS_INTERNAL_ERROR,
};

class Status {
public:
    Status() noexcept = default;
    Status(StatusCode code, std::string message) noexcept
        : code_(code), message_(std::move(message)) {}

    static Status ok() noexcept { return Status{}; }
    static Status error(StatusCode code, std::string message) {
        return Status(code, std::move(message));
    }

    [[nodiscard]] bool is_ok() const noexcept { return code_ == StatusCode::Ok; }
    [[nodiscard]] explicit operator bool() const noexcept { return is_ok(); }
    [[nodiscard]] StatusCode code() const noexcept { return code_; }
    [[nodiscard]] mv_status_code_t c_code() const noexcept {
        return static_cast<mv_status_code_t>(code_);
    }
    [[nodiscard]] const std::string& message() const noexcept { return message_; }

private:
    StatusCode code_ = StatusCode::Ok;
    std::string message_;
};

template <typename T>
class Result {
public:
    Result(T value) noexcept(std::is_nothrow_move_constructible_v<T>)
        : status_(Status::ok()), value_(std::move(value)), has_value_(true) {}

    Result(Status err) noexcept
        : status_(std::move(err)), has_value_(false) {}

    [[nodiscard]] bool is_ok() const noexcept { return has_value_ && status_.is_ok(); }
    [[nodiscard]] explicit operator bool() const noexcept { return is_ok(); }
    [[nodiscard]] const Status& status() const noexcept { return status_; }

    [[nodiscard]] T& value() & noexcept { return value_; }
    [[nodiscard]] const T& value() const& noexcept { return value_; }
    [[nodiscard]] T&& value() && noexcept { return std::move(value_); }

private:
    Status status_;
    T value_{};
    bool has_value_ = false;
};

} // namespace mv
