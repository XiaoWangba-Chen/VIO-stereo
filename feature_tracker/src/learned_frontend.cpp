#include "learned_frontend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

#ifdef VINS_STANDALONE
namespace vins_frontend {
#endif

namespace
{
const char CACHE_MAGIC[8] = {'V', 'I', 'N', 'S', 'L', 'G', '0', '1'};
const uint32_t CACHE_VERSION = 1;
const uint32_t MAX_CACHE_FRAMES = 1000000;
const uint32_t MAX_POINTS_PER_FRAME = 10000;

template <typename T>
bool readValue(std::ifstream &stream, T &value)
{
    stream.read(reinterpret_cast<char *>(&value), sizeof(T));
    return static_cast<bool>(stream);
}

bool finitePoint(const cv::Point2f &point)
{
    return std::isfinite(point.x) && std::isfinite(point.y);
}
}

bool LearnedResultCache::load(const std::string &path, std::string &error)
{
    frames_.clear();
    std::ifstream stream(path.c_str(), std::ios::binary);
    if (!stream)
    {
        error = "cannot open learned-result cache: " + path;
        return false;
    }
    char magic[sizeof(CACHE_MAGIC)];
    stream.read(magic, sizeof(magic));
    uint32_t version = 0;
    uint32_t frame_count = 0;
    if (!stream || std::memcmp(magic, CACHE_MAGIC, sizeof(magic)) != 0 ||
        !readValue(stream, version) || version != CACHE_VERSION ||
        !readValue(stream, frame_count) || frame_count > MAX_CACHE_FRAMES)
    {
        error = "invalid learned-result cache header: " + path;
        return false;
    }

    for (uint32_t frame_index = 0; frame_index < frame_count; ++frame_index)
    {
        LearnedFrameResult frame;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t keypoint_count = 0;
        uint32_t match_count = 0;
        if (!readValue(stream, frame.timestamp_ns) || !readValue(stream, width) ||
            !readValue(stream, height) || !readValue(stream, keypoint_count) ||
            keypoint_count > MAX_POINTS_PER_FRAME)
        {
            error = "truncated learned-result cache at frame " + std::to_string(frame_index);
            frames_.clear();
            return false;
        }
        frame.image_width = static_cast<int>(width);
        frame.image_height = static_cast<int>(height);
        frame.keypoints.resize(keypoint_count);
        for (uint32_t index = 0; index < keypoint_count; ++index)
        {
            LearnedKeypoint &point = frame.keypoints[index];
            if (!readValue(stream, point.point.x) || !readValue(stream, point.point.y) ||
                !readValue(stream, point.score) || !finitePoint(point.point) ||
                !std::isfinite(point.score))
            {
                error = "invalid learned keypoint at frame " + std::to_string(frame_index);
                frames_.clear();
                return false;
            }
        }
        if (!readValue(stream, match_count) || match_count > MAX_POINTS_PER_FRAME)
        {
            error = "invalid learned match count at frame " + std::to_string(frame_index);
            frames_.clear();
            return false;
        }
        frame.matches.resize(match_count);
        for (uint32_t index = 0; index < match_count; ++index)
        {
            LearnedMatch &match = frame.matches[index];
            if (!readValue(stream, match.previous.x) || !readValue(stream, match.previous.y) ||
                !readValue(stream, match.current.x) || !readValue(stream, match.current.y) ||
                !readValue(stream, match.score) || !finitePoint(match.previous) ||
                !finitePoint(match.current) || !std::isfinite(match.score))
            {
                error = "invalid learned match at frame " + std::to_string(frame_index);
                frames_.clear();
                return false;
            }
        }
        if (width == 0 || height == 0 || frames_.count(frame.timestamp_ns) != 0)
        {
            error = "invalid dimensions or duplicate timestamp in learned-result cache";
            frames_.clear();
            return false;
        }
        frames_.emplace(frame.timestamp_ns, std::move(frame));
    }
    if (stream.peek() != std::ifstream::traits_type::eof())
    {
        error = "learned-result cache has trailing data: " + path;
        frames_.clear();
        return false;
    }
    return true;
}

const LearnedFrameResult *LearnedResultCache::find(uint64_t timestamp_ns) const
{
    const auto found = frames_.find(timestamp_ns);
    return found == frames_.end() ? nullptr : &found->second;
}

std::size_t LearnedResultCache::size() const
{
    return frames_.size();
}

std::vector<LearnedKeypoint> selectLearnedCandidates(
    const std::vector<LearnedKeypoint> &candidates,
    const std::vector<cv::Point2f> &existing,
    const cv::Mat &mask,
    int maximum_count,
    float minimum_distance,
    float minimum_score)
{
    std::vector<LearnedKeypoint> ordered = candidates;
    std::stable_sort(ordered.begin(), ordered.end(),
                     [](const LearnedKeypoint &a, const LearnedKeypoint &b) {
        return a.score > b.score;
    });
    std::vector<LearnedKeypoint> selected;
    std::vector<cv::Point2f> occupied = existing;
    const float minimum_distance_squared = minimum_distance * minimum_distance;
    for (const LearnedKeypoint &candidate : ordered)
    {
        if (static_cast<int>(occupied.size()) >= maximum_count)
            break;
        const int x = cvRound(candidate.point.x);
        const int y = cvRound(candidate.point.y);
        if (candidate.score < minimum_score || !finitePoint(candidate.point) || x < 0 || y < 0 ||
            x >= mask.cols || y >= mask.rows || mask.at<uchar>(y, x) == 0)
            continue;
        bool separated = true;
        for (const cv::Point2f &point : occupied)
        {
            const cv::Point2f delta = point - candidate.point;
            if (delta.dot(delta) < minimum_distance_squared)
            {
                separated = false;
                break;
            }
        }
        if (!separated)
            continue;
        selected.push_back(candidate);
        occupied.push_back(candidate.point);
    }
    return selected;
}


#ifdef VINS_STANDALONE
} // namespace vins_frontend
#endif
