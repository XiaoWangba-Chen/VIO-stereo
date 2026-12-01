#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include <opencv2/core/core.hpp>

#ifdef VINS_STANDALONE
namespace vins_frontend {
#endif

struct LearnedKeypoint
{
    LearnedKeypoint() : score(0.0f) {}
    LearnedKeypoint(const cv::Point2f &point_value, float score_value)
        : point(point_value), score(score_value) {}
    cv::Point2f point;
    float score;
};

struct LearnedMatch
{
    LearnedMatch() : score(0.0f) {}
    cv::Point2f previous;
    cv::Point2f current;
    float score;
};

struct LearnedFrameResult
{
    uint64_t timestamp_ns = 0;
    int image_width = 0;
    int image_height = 0;
    std::vector<LearnedKeypoint> keypoints;
    std::vector<LearnedMatch> matches;
};

// Replay provider for deterministic evaluation.  The tracker-facing data model is
// deliberately independent of the inference runtime so an online TensorRT/NPU
// provider can replace this class without changing feature-ID fusion.
class LearnedResultCache
{
  public:
    bool load(const std::string &path, std::string &error);
    const LearnedFrameResult *find(uint64_t timestamp_ns) const;
    std::size_t size() const;

  private:
    std::map<uint64_t, LearnedFrameResult> frames_;
};

std::vector<LearnedKeypoint> selectLearnedCandidates(
    const std::vector<LearnedKeypoint> &candidates,
    const std::vector<cv::Point2f> &existing,
    const cv::Mat &mask,
    int maximum_count,
    float minimum_distance,
    float minimum_score);

#ifdef VINS_STANDALONE
} // namespace vins_frontend
#endif
