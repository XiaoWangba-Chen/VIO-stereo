#pragma once

#ifndef VINS_STANDALONE
#include <ros/ros.h>
#include <std_msgs/Header.h>
using VinsHeader = std_msgs::Header;
#else
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

// Native builds carry measurement time only; ROS builds retain the original Header ABI.
struct VinsHeader {
    struct Stamp {
        std::int64_t ns{0};
        double toSec() const { return static_cast<double>(ns) * 1e-9; }
        std::uint64_t toNSec() const { return static_cast<std::uint64_t>(ns); }
    } stamp;
};
#define ROS_DEBUG(...) ((void)0)
#define ROS_DEBUG_STREAM(...) ((void)0)
#define ROS_INFO(...) do { std::fprintf(stderr, "[vins] "); std::fprintf(stderr, __VA_ARGS__); std::fputc('\n', stderr); } while (false)
#define ROS_WARN(...) ROS_INFO(__VA_ARGS__)
#define ROS_ERROR(...) ROS_INFO(__VA_ARGS__)
#define ROS_INFO_STREAM(message) do { std::cerr << "[vins] " << message << '\n'; } while (false)
#define ROS_WARN_STREAM(message) ROS_INFO_STREAM(message)
#define ROS_ERROR_STREAM(message) ROS_INFO_STREAM(message)
#define VINS_THROTTLE(seconds, statement) do { \
    static auto last = std::chrono::steady_clock::time_point::min(); \
    const auto now = std::chrono::steady_clock::now(); \
    if (last == std::chrono::steady_clock::time_point::min() || \
        std::chrono::duration<double>(now - last).count() >= (seconds)) { last = now; statement; } \
} while (false)
#define ROS_INFO_THROTTLE(seconds, ...) VINS_THROTTLE(seconds, ROS_INFO(__VA_ARGS__))
#define ROS_ERROR_STREAM_THROTTLE(seconds, message) VINS_THROTTLE(seconds, ROS_ERROR_STREAM(message))
#define ROS_ASSERT(condition) do { if (!(condition)) throw std::runtime_error("VINS assertion: " #condition); } while (false)
#define ROS_BREAK() throw std::runtime_error("VINS worker creation failed")
#endif
