#include "feature_tracker.h"

#include <set>

#ifdef VINS_STANDALONE
namespace vins_frontend {
#endif

int FeatureTracker::n_id = 0;

bool inBorder(const cv::Point2f &pt)
{
    const int BORDER_SIZE = 1;
    int img_x = cvRound(pt.x);
    int img_y = cvRound(pt.y);
    return BORDER_SIZE <= img_x && img_x < COL - BORDER_SIZE && BORDER_SIZE <= img_y && img_y < ROW - BORDER_SIZE;
}

void reduceVector(vector<cv::Point2f> &v, vector<uchar> status)
{
    int j = 0;
    for (int i = 0; i < int(v.size()); i++)
        if (status[i])
            v[j++] = v[i];
    v.resize(j);
}

void reduceVector(vector<int> &v, vector<uchar> status)
{
    int j = 0;
    for (int i = 0; i < int(v.size()); i++)
        if (status[i])
            v[j++] = v[i];
    v.resize(j);
}

void reduceVector(vector<float> &v, vector<uchar> status)
{
    int j = 0;
    for (int i = 0; i < int(v.size()); i++)
        if (status[i])
            v[j++] = v[i];
    v.resize(j);
}


FeatureTracker::FeatureTracker()
{
}

void FeatureTracker::setMask()
{
    if(FISHEYE)
        mask = fisheye_mask.clone();
    else
        mask = cv::Mat(ROW, COL, CV_8UC1, cv::Scalar(255));
    

    cv::Mat response;
    if (FEATURE_GRID_ENABLE)
        cv::cornerMinEigenVal(forw_img, response, 3);
    vector<GridFeatureCandidate> candidates;
    candidates.reserve(forw_pts.size());
    quality_rejected_count = 0;
    for (unsigned int i = 0; i < forw_pts.size(); i++)
    {
        const cv::Point2f &point = forw_pts[i];
        const float border = std::min(std::min(point.x, point.y),
                                      std::min(COL - 1.0f - point.x, ROW - 1.0f - point.y));
        if (FEATURE_GRID_ENABLE &&
            (border < FEATURE_BORDER_MARGIN || track_errors[i] > FEATURE_KLT_ERROR_MAX))
        {
            quality_rejected_count++;
            continue;
        }
        const int x = std::max(0, std::min(COL - 1, cvRound(point.x)));
        const int y = std::max(0, std::min(ROW - 1, cvRound(point.y)));
        const float corner = FEATURE_GRID_ENABLE ? response.at<float>(y, x) : 0.0f;
        candidates.push_back(GridFeatureCandidate{point, ids[i], track_cnt[i], track_errors[i],
                                                   corner, border});
    }
    candidates = selectGridFeatures(candidates, mask, COL, ROW, FEATURE_GRID_ROWS,
                                    FEATURE_GRID_COLS, MAX_CNT, MIN_DIST,
                                    FEATURE_GRID_ENABLE != 0);

    forw_pts.clear();
    ids.clear();
    track_cnt.clear();
    track_errors.clear();
    corner_scores.clear();

    vector<int> cell_counts(FEATURE_GRID_ROWS * FEATURE_GRID_COLS, 0);

    for (const GridFeatureCandidate &candidate : candidates)
    {
        const int col = std::min(FEATURE_GRID_COLS - 1,
                                 std::max(0, int(candidate.point.x * FEATURE_GRID_COLS / COL)));
        const int row = std::min(FEATURE_GRID_ROWS - 1,
                                 std::max(0, int(candidate.point.y * FEATURE_GRID_ROWS / ROW)));
        const int cell = row * FEATURE_GRID_COLS + col;
        forw_pts.push_back(candidate.point);
        ids.push_back(candidate.id);
        track_cnt.push_back(candidate.age);
        track_errors.push_back(candidate.error);
        corner_scores.push_back(candidate.corner);
        cell_counts[cell]++;
    }
    grid_occupied_cells = std::count_if(cell_counts.begin(), cell_counts.end(),
                                        [](int count) { return count > 0; });
    grid_entropy = 0.0;
    if (!forw_pts.empty() && cell_counts.size() > 1)
    {
        for (const int count : cell_counts)
        {
            if (count == 0)
                continue;
            const double probability = static_cast<double>(count) / forw_pts.size();
            grid_entropy -= probability * std::log(probability);
        }
        grid_entropy /= std::log(static_cast<double>(cell_counts.size()));
    }
}

void FeatureTracker::addPoints()
{
    for (auto &p : n_pts)
    {
        forw_pts.push_back(p);
        ids.push_back(-1);
        track_cnt.push_back(1);
        track_errors.push_back(0.0f);
        corner_scores.push_back(0.0f);
    }
}

void FeatureTracker::detectGridPoints()
{
    n_pts.clear();
    int remaining = MAX_CNT - static_cast<int>(forw_pts.size());
    if (remaining <= 0)
        return;
    const int cell_quota = (MAX_CNT + FEATURE_GRID_ROWS * FEATURE_GRID_COLS - 1) /
                           (FEATURE_GRID_ROWS * FEATURE_GRID_COLS);
    vector<int> counts(FEATURE_GRID_ROWS * FEATURE_GRID_COLS, 0);
    for (const cv::Point2f &point : forw_pts)
    {
        const int col = std::min(FEATURE_GRID_COLS - 1, int(point.x * FEATURE_GRID_COLS / COL));
        const int row = std::min(FEATURE_GRID_ROWS - 1, int(point.y * FEATURE_GRID_ROWS / ROW));
        counts[row * FEATURE_GRID_COLS + col]++;
    }
    for (int row = 0; row < FEATURE_GRID_ROWS && remaining > 0; ++row)
    {
        const int y0 = row * ROW / FEATURE_GRID_ROWS;
        const int y1 = (row + 1) * ROW / FEATURE_GRID_ROWS;
        for (int col = 0; col < FEATURE_GRID_COLS && remaining > 0; ++col)
        {
            const int cell = row * FEATURE_GRID_COLS + col;
            const int wanted = std::min(remaining, std::max(0, cell_quota - counts[cell]));
            if (wanted == 0)
                continue;
            const int x0 = col * COL / FEATURE_GRID_COLS;
            const int x1 = (col + 1) * COL / FEATURE_GRID_COLS;
            const cv::Rect roi(x0, y0, x1 - x0, y1 - y0);
            vector<cv::Point2f> local;
            cv::goodFeaturesToTrack(forw_img(roi), local, wanted, 0.01, MIN_DIST, mask(roi));
            for (cv::Point2f point : local)
            {
                point += cv::Point2f(float(x0), float(y0));
                n_pts.push_back(point);
                cv::circle(mask, point, MIN_DIST, 0, -1);
                remaining--;
            }
        }
    }
}

void FeatureTracker::readImage(const cv::Mat &_img, double _cur_time,
                               const Eigen::Matrix3d *rotation_prediction,
                               const LearnedFrameResult *learned_result)
{
    cv::Mat img;
    TicToc t_r;
    cur_time = _cur_time;
    processed_image_count++;

    if (EQUALIZE)
    {
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(3.0, cv::Size(8, 8));
        TicToc t_c;
        clahe->apply(_img, img);
        ROS_DEBUG("CLAHE costs: %fms", t_c.toc());
    }
    else
        img = _img;

    if (forw_img.empty())
    {
        prev_img = cur_img = forw_img = img;
    }
    else
    {
        forw_img = img;
    }

    const vector<cv::Point2f> source_prev_pts = prev_pts;
    const vector<cv::Point2f> source_cur_pts = cur_pts;
    const vector<cv::Point2f> source_cur_un_pts = cur_un_pts;
    const vector<int> source_ids = ids;
    const vector<int> source_track_cnt = track_cnt;
    const vector<float> source_corner_scores = corner_scores;

    forw_pts.clear();
    last_klt_input = static_cast<int>(cur_pts.size());
    last_klt_survived = 0;

    if (cur_pts.size() > 0)
    {
        TicToc t_o;
        vector<uchar> status;
        vector<float> err;
        int flags = 0;
        if (rotation_prediction)
        {
            forw_pts.resize(cur_pts.size());
            for (std::size_t i = 0; i < cur_pts.size(); ++i)
            {
                Eigen::Vector3d ray;
                m_camera->liftProjective(Eigen::Vector2d(cur_pts[i].x, cur_pts[i].y), ray);
                Eigen::Vector2d pixel;
                m_camera->spaceToPlane((*rotation_prediction) * ray, pixel);
                if (pixel.array().isFinite().all() && pixel.x() >= 0.0 && pixel.x() < COL &&
                    pixel.y() >= 0.0 && pixel.y() < ROW)
                    forw_pts[i] = cv::Point2f(pixel.x(), pixel.y());
                else
                    forw_pts[i] = cur_pts[i];
            }
            flags = cv::OPTFLOW_USE_INITIAL_FLOW;
        }
        cv::calcOpticalFlowPyrLK(cur_img, forw_img, cur_pts, forw_pts, status, err,
                                 cv::Size(21, 21), 3,
                                 cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS,
                                                  30, 0.01), flags);
        track_errors = err;

        for (int i = 0; i < int(forw_pts.size()); i++)
            if (status[i] && !inBorder(forw_pts[i]))
                status[i] = 0;
        reduceVector(prev_pts, status);
        reduceVector(cur_pts, status);
        reduceVector(forw_pts, status);
        reduceVector(ids, status);
        reduceVector(cur_un_pts, status);
        reduceVector(track_cnt, status);
        reduceVector(track_errors, status);
        if (!corner_scores.empty())
            reduceVector(corner_scores, status);
        last_klt_survived = static_cast<int>(forw_pts.size());
        ROS_DEBUG("temporal optical flow costs: %fms", t_o.toc());
    }

    learned_keypoint_count = learned_result ? static_cast<int>(learned_result->keypoints.size()) : 0;
    learned_match_count = learned_result ? static_cast<int>(learned_result->matches.size()) : 0;
    learned_recovered_count = 0;
    learned_added_count = 0;
    const double klt_survival = last_klt_input == 0 ? 1.0 :
        static_cast<double>(last_klt_survived) / last_klt_input;
    const bool learned_rescue_requested = learned_result && !source_cur_pts.empty() &&
        (static_cast<int>(forw_pts.size()) < LEARNED_MIN_ACTIVE_TRACKS ||
         klt_survival < LEARNED_KLT_SURVIVAL_TRIGGER);
    if (learned_rescue_requested)
        recoverWithLearnedMatches(*learned_result, source_prev_pts, source_cur_pts,
                                  source_cur_un_pts, source_ids, source_track_cnt,
                                  source_corner_scores);

    for (auto &n : track_cnt)
        n++;

    if (PUB_THIS_FRAME)
    {
        rejectWithF();
        ROS_DEBUG("set mask begins");
        TicToc t_m;
        setMask();
        ROS_DEBUG("set mask costs %fms", t_m.toc());

        ROS_DEBUG("detect feature begins");
        TicToc t_t;
        const bool learned_supplement_requested = learned_result &&
            !learned_result->keypoints.empty() &&
            (processed_image_count <= static_cast<uint64_t>(LEARNED_BOOTSTRAP_FRAMES) ||
             static_cast<int>(forw_pts.size()) < LEARNED_SUPPLEMENT_TRIGGER_TRACKS);
        if (learned_supplement_requested)
        {
            const std::vector<LearnedKeypoint> selected = selectLearnedCandidates(
                learned_result->keypoints, forw_pts, mask, MAX_CNT,
                static_cast<float>(MIN_DIST), static_cast<float>(LEARNED_MIN_DETECTION_SCORE));
            n_pts.clear();
            for (const LearnedKeypoint &candidate : selected)
                n_pts.push_back(candidate.point);
            if (!n_pts.empty())
                cv::cornerSubPix(forw_img, n_pts, cv::Size(5, 5), cv::Size(-1, -1),
                                 cv::TermCriteria(cv::TermCriteria::COUNT |
                                                  cv::TermCriteria::EPS, 15, 0.01));
            vector<cv::Point2f> refined_points;
            for (const cv::Point2f &point : n_pts)
            {
                if (!inBorder(point) || mask.at<uchar>(cvRound(point.y), cvRound(point.x)) == 0)
                    continue;
                refined_points.push_back(point);
                cv::circle(mask, point, MIN_DIST, 0, -1);
            }
            n_pts.swap(refined_points);
            learned_added_count = static_cast<int>(n_pts.size());
            addPoints();
        }
        int n_max_cnt = MAX_CNT - static_cast<int>(forw_pts.size());
        if (n_max_cnt > 0)
        {
            if(mask.empty())
                cout << "mask is empty " << endl;
            if (mask.type() != CV_8UC1)
                cout << "mask type wrong " << endl;
            if (mask.size() != forw_img.size())
                cout << "wrong size " << endl;
            if (FEATURE_GRID_ENABLE)
                detectGridPoints();
            else
                cv::goodFeaturesToTrack(forw_img, n_pts, MAX_CNT - forw_pts.size(), 0.01, MIN_DIST, mask);
        }
        else
            n_pts.clear();
        ROS_DEBUG("detect feature costs: %fms", t_t.toc());

        ROS_DEBUG("add feature begins");
        TicToc t_a;
        addPoints();
        ROS_DEBUG("selectFeature costs: %fms", t_a.toc());
    }
    prev_img = cur_img;
    prev_pts = cur_pts;
    prev_un_pts = cur_un_pts;
    cur_img = forw_img;
    cur_pts = forw_pts;
    undistortedPoints();
    prev_time = cur_time;
}

void FeatureTracker::recoverWithLearnedMatches(
    const LearnedFrameResult &result,
    const vector<cv::Point2f> &source_prev_pts,
    const vector<cv::Point2f> &source_cur_pts,
    const vector<cv::Point2f> &source_cur_un_pts,
    const vector<int> &source_ids,
    const vector<int> &source_track_cnt,
    const vector<float> &source_corner_scores)
{
    if (source_cur_pts.size() != source_ids.size() ||
        source_cur_pts.size() != source_track_cnt.size())
        return;
    std::set<int> active_ids(ids.begin(), ids.end());
    std::set<int> proposed_ids;
    vector<cv::Point2f> previous_points;
    vector<cv::Point2f> current_initial;
    vector<std::size_t> source_indices;
    const float association_squared = static_cast<float>(
        LEARNED_ASSOCIATION_RADIUS * LEARNED_ASSOCIATION_RADIUS);
    for (const LearnedMatch &match : result.matches)
    {
        if (match.score < LEARNED_MIN_MATCH_SCORE || !inBorder(match.current))
            continue;
        std::size_t best = source_cur_pts.size();
        float best_distance = association_squared;
        for (std::size_t index = 0; index < source_cur_pts.size(); ++index)
        {
            const cv::Point2f delta = source_cur_pts[index] - match.previous;
            const float distance = delta.dot(delta);
            if (distance <= best_distance)
            {
                best_distance = distance;
                best = index;
            }
        }
        if (best == source_cur_pts.size() || source_ids[best] < 0 ||
            active_ids.count(source_ids[best]) || proposed_ids.count(source_ids[best]))
            continue;
        bool duplicate_position = false;
        for (const cv::Point2f &point : forw_pts)
            if (cv::norm(point - match.current) < 2.0)
                duplicate_position = true;
        if (duplicate_position)
            continue;
        proposed_ids.insert(source_ids[best]);
        previous_points.push_back(source_cur_pts[best]);
        current_initial.push_back(match.current);
        source_indices.push_back(best);
    }
    if (previous_points.empty())
        return;

    vector<uchar> forward_status;
    vector<float> forward_error;
    cv::calcOpticalFlowPyrLK(cur_img, forw_img, previous_points, current_initial,
                             forward_status, forward_error, cv::Size(15, 15), 2,
                             cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS,
                                              20, 0.01), cv::OPTFLOW_USE_INITIAL_FLOW);
    vector<cv::Point2f> backward = previous_points;
    vector<uchar> backward_status;
    vector<float> backward_error;
    cv::calcOpticalFlowPyrLK(forw_img, cur_img, current_initial, backward,
                             backward_status, backward_error, cv::Size(15, 15), 2,
                             cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS,
                                              20, 0.01), cv::OPTFLOW_USE_INITIAL_FLOW);

    for (std::size_t candidate = 0; candidate < source_indices.size(); ++candidate)
    {
        if (!forward_status[candidate] || !backward_status[candidate] ||
            !inBorder(current_initial[candidate]) ||
            cv::norm(backward[candidate] - previous_points[candidate]) > LEARNED_FB_THRESHOLD)
            continue;
        const std::size_t source = source_indices[candidate];
        prev_pts.push_back(source < source_prev_pts.size() ?
                           source_prev_pts[source] : source_cur_pts[source]);
        cur_pts.push_back(source_cur_pts[source]);
        forw_pts.push_back(current_initial[candidate]);
        ids.push_back(source_ids[source]);
        cur_un_pts.push_back(source < source_cur_un_pts.size() ?
                             source_cur_un_pts[source] : cv::Point2f());
        track_cnt.push_back(source_track_cnt[source]);
        track_errors.push_back(forward_error[candidate]);
        corner_scores.push_back(source < source_corner_scores.size() ?
                                source_corner_scores[source] : 0.0f);
        learned_recovered_count++;
    }
}

void FeatureTracker::rejectWithF()
{
    last_ransac_input = 0;
    last_ransac_inliers = 0;
    if (forw_pts.size() >= 8)
    {
        ROS_DEBUG("FM ransac begins");
        TicToc t_f;

        // cur_pts 和 forw_pts 分别是同一批特征点在前后两帧中的原始像素坐标。
        // 原始像素坐标含有相机畸变，不能直接套用理想针孔相机的基础矩阵模型，
        // 因此下面先将它们转换到一个无畸变的“虚拟针孔相机”像素平面。
        vector<cv::Point2f> un_cur_pts(cur_pts.size()), un_forw_pts(forw_pts.size());
        for (unsigned int i = 0; i < cur_pts.size(); i++)
        {
            Eigen::Vector3d tmp_p;

            // 将当前帧的像素点 (u, v) 通过实际相机模型反投影成相机坐标系中的
            // 一条观察射线 (X, Y, Z)。tmp_p 只表示方向，不是真实的三维地图点。
            m_camera->liftProjective(Eigen::Vector2d(cur_pts[i].x, cur_pts[i].y), tmp_p);

            // 先用 X/Z、Y/Z 得到无畸变归一化坐标，再用人为设定的虚拟内参
            // fx = fy = FOCAL_LENGTH、cx = COL/2、cy = ROW/2 投影回像素尺度：
            // u' = FOCAL_LENGTH * X/Z + COL/2
            // v' = FOCAL_LENGTH * Y/Z + ROW/2
            // 这样 F_THRESHOLD 就可以继续使用直观的“像素级”阈值。
            tmp_p.x() = FOCAL_LENGTH * tmp_p.x() / tmp_p.z() + COL / 2.0;
            tmp_p.y() = FOCAL_LENGTH * tmp_p.y() / tmp_p.z() + ROW / 2.0;
            un_cur_pts[i] = cv::Point2f(tmp_p.x(), tmp_p.y());

            // 对下一帧中与之对应的光流跟踪点执行完全相同的去畸变和虚拟投影。
            // 因而 un_cur_pts[i] 与 un_forw_pts[i] 仍然是同一个特征的匹配点对。
            m_camera->liftProjective(Eigen::Vector2d(forw_pts[i].x, forw_pts[i].y), tmp_p);
            tmp_p.x() = FOCAL_LENGTH * tmp_p.x() / tmp_p.z() + COL / 2.0;
            tmp_p.y() = FOCAL_LENGTH * tmp_p.y() / tmp_p.z() + ROW / 2.0;
            un_forw_pts[i] = cv::Point2f(tmp_p.x(), tmp_p.y());
        }

        vector<uchar> status;

        // 在无畸变点对上使用基础矩阵 RANSAC：满足主要相机运动几何约束的点
        // status 为 1，光流误匹配或不符合该运动模型的点 status 为 0。
        cv::findFundamentalMat(un_cur_pts, un_forw_pts, cv::FM_RANSAC, F_THRESHOLD, 0.99, status);
        int size_a = cur_pts.size();
        last_ransac_input = size_a;
        last_ransac_inliers = static_cast<int>(std::count(status.begin(), status.end(), uchar(1)));
        reduceVector(prev_pts, status);
        reduceVector(cur_pts, status);
        reduceVector(forw_pts, status);
        reduceVector(cur_un_pts, status);
        reduceVector(ids, status);
        reduceVector(track_cnt, status);
        reduceVector(track_errors, status);
        if (!corner_scores.empty())
            reduceVector(corner_scores, status);
        ROS_DEBUG("FM ransac: %d -> %lu: %f", size_a, forw_pts.size(), 1.0 * forw_pts.size() / size_a);
        ROS_DEBUG("FM ransac costs: %fms", t_f.toc());
    }
}

bool FeatureTracker::updateID(unsigned int i)
{
    if (i < ids.size())
    {
        if (ids[i] == -1)
            ids[i] = n_id++;
        return true;
    }
    else
        return false;
}

void FeatureTracker::readIntrinsicParameter(const string &calib_file)
{
    ROS_INFO("reading paramerter of camera %s", calib_file.c_str());
    m_camera = CameraFactory::instance()->generateCameraFromYamlFile(calib_file);
}

void FeatureTracker::showUndistortion(const string &name)
{
    cv::Mat undistortedImg(ROW + 600, COL + 600, CV_8UC1, cv::Scalar(0));
    vector<Eigen::Vector2d> distortedp, undistortedp;
    for (int i = 0; i < COL; i++)
        for (int j = 0; j < ROW; j++)
        {
            Eigen::Vector2d a(i, j);
            Eigen::Vector3d b;
            m_camera->liftProjective(a, b);
            distortedp.push_back(a);
            undistortedp.push_back(Eigen::Vector2d(b.x() / b.z(), b.y() / b.z()));
            //printf("%f,%f->%f,%f,%f\n)\n", a.x(), a.y(), b.x(), b.y(), b.z());
        }
    for (int i = 0; i < int(undistortedp.size()); i++)
    {
        cv::Mat pp(3, 1, CV_32FC1);
        pp.at<float>(0, 0) = undistortedp[i].x() * FOCAL_LENGTH + COL / 2;
        pp.at<float>(1, 0) = undistortedp[i].y() * FOCAL_LENGTH + ROW / 2;
        pp.at<float>(2, 0) = 1.0;
        //cout << trackerData[0].K << endl;
        //printf("%lf %lf\n", p.at<float>(1, 0), p.at<float>(0, 0));
        //printf("%lf %lf\n", pp.at<float>(1, 0), pp.at<float>(0, 0));
        if (pp.at<float>(1, 0) + 300 >= 0 && pp.at<float>(1, 0) + 300 < ROW + 600 && pp.at<float>(0, 0) + 300 >= 0 && pp.at<float>(0, 0) + 300 < COL + 600)
        {
            undistortedImg.at<uchar>(pp.at<float>(1, 0) + 300, pp.at<float>(0, 0) + 300) = cur_img.at<uchar>(distortedp[i].y(), distortedp[i].x());
        }
        else
        {
            //ROS_ERROR("(%f %f) -> (%f %f)", distortedp[i].y, distortedp[i].x, pp.at<float>(1, 0), pp.at<float>(0, 0));
        }
    }
    cv::imshow(name, undistortedImg);
    cv::waitKey(0);
}

void FeatureTracker::undistortedPoints()
{
    cur_un_pts.clear();
    cur_un_pts_map.clear();
    //cv::undistortPoints(cur_pts, un_pts, K, cv::Mat());
    for (unsigned int i = 0; i < cur_pts.size(); i++)
    {
        Eigen::Vector2d a(cur_pts[i].x, cur_pts[i].y);
        Eigen::Vector3d b;
        m_camera->liftProjective(a, b);
        cur_un_pts.push_back(cv::Point2f(b.x() / b.z(), b.y() / b.z()));
        cur_un_pts_map.insert(make_pair(ids[i], cv::Point2f(b.x() / b.z(), b.y() / b.z())));
        //printf("cur pts id %d %f %f", ids[i], cur_un_pts[i].x, cur_un_pts[i].y);
    }
    // caculate points velocity
    if (!prev_un_pts_map.empty())
    {
        double dt = cur_time - prev_time;
        pts_velocity.clear();
        for (unsigned int i = 0; i < cur_un_pts.size(); i++)
        {
            if (ids[i] != -1)
            {
                std::map<int, cv::Point2f>::iterator it;
                it = prev_un_pts_map.find(ids[i]);
                if (it != prev_un_pts_map.end())
                {
                    double v_x = (cur_un_pts[i].x - it->second.x) / dt;
                    double v_y = (cur_un_pts[i].y - it->second.y) / dt;
                    pts_velocity.push_back(cv::Point2f(v_x, v_y));
                }
                else
                    pts_velocity.push_back(cv::Point2f(0, 0));
            }
            else
            {
                pts_velocity.push_back(cv::Point2f(0, 0));
            }
        }
    }
    else
    {
        for (unsigned int i = 0; i < cur_pts.size(); i++)
        {
            pts_velocity.push_back(cv::Point2f(0, 0));
        }
    }
    prev_un_pts_map = cur_un_pts_map;
}

#ifdef VINS_STANDALONE
} // namespace vins_frontend
#endif
