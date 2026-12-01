#ifndef PLAN_ENV_TRACKED_LIDAR_OCCUPANCY_H
#define PLAN_ENV_TRACKED_LIDAR_OCCUPANCY_H

#include <plan_env/dynamic_point_buffer.h>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace plan_env {

// Undo the contribution of a particular measured moving surface. The caller
// owns the log-odds grid. This ledger can only restore the value preceding
// this surface's first hit; it never supplies a new free-space measurement.
class TrackedLidarOccupancy
{
public:
  struct Restore { int address; double prior; };

  bool empty() const { return cells_.empty(); }

  void reset()
  {
    cells_.clear();
    frames_.clear();
    tracks_.clear();
    future_ = DynamicPointSnapshot();
    latest_scan_ = last_pair_ = 0;
    enabled_ = false;
  }

  void beginScan(std::uint64_t stamp, const Eigen::Isometry3d &input_from_world,
                 double leaf, double resolution)
  {
    if (stamp <= latest_scan_ || !input_from_world.matrix().allFinite() ||
        !std::isfinite(leaf) || leaf < .01 || leaf > .25 ||
        !std::isfinite(resolution) || resolution <= 0.0) {
      reset();
      return;
    }
    latest_scan_ = stamp;
    while (!frames_.empty() && (stamp - frames_.front().stamp > pair_window_ ||
                                frames_.size() >= 8))
      discardFront();
    frames_.emplace_back();
    Frame &frame = frames_.back();
    frame.stamp = stamp;
    frame.input_from_world = input_from_world;
    frame.inverse_leaf = 1.0f / static_cast<float>(leaf);
    frame.guard = std::max(1.4 * leaf, 2.0 * resolution);
    enabled_ = true;
  }

  // protected_prior means that the original candidate was already occupied.
  // A static-prior cell must be skipped independently by the caller, even if
  // the cell used to have a tracked contribution.
  void hit(int address, const Eigen::Vector3d &point, double prior,
           bool protected_prior)
  {
    if (!enabled_) return;
    auto found = cells_.find(address);
    if (found == cells_.end() && protected_prior) return;
    if (!point.allFinite() || !std::isfinite(prior)) {
      cells_.erase(address);
      return;
    }
    Frame &frame = frames_.back();
    if (found == cells_.end()) {
      if (cells_.size() >= 24000) {
        reset();
        return;
      }
      found = cells_.emplace(address, Cell()).first;
      found->second.prior = prior;
      found->second.since = frame.stamp;
      found->second.point = point;
    }
    Cell &cell = found->second;
    cell.last_hit = frame.stamp;
    auto &keys = frame.hits[address];
    const Leaf key = frame.leaf(point);
    if (std::find(keys.begin(), keys.end(), key) == keys.end()) {
      if (keys.size() >= 16) {
        cells_.erase(found);
        return;
      }
      keys.push_back(key);
    }
  }

  // The ordinary real-ray update supersedes all earlier contributions.
  void miss(int address)
  {
    if (!cells_.empty()) cells_.erase(address);
  }

  std::vector<Restore> finishScan(const DynamicPointSnapshot &latest)
  {
    std::vector<Restore> restore;
    if (!enabled_) return restore;
    enabled_ = false;
    const auto stamp = latest.stamp.toNSec();
    if (latest.valid && latest.has_track_ids && stamp > last_pair_ &&
        latest.points.size() <= 4000 && stamp > latest_scan_ &&
        stamp - latest_scan_ <= pair_window_)
      future_ = latest;
    if (future_.valid && future_.stamp.toNSec() <= latest_scan_) {
      pair(future_, restore);
      future_ = DynamicPointSnapshot();
    }
    if (latest.valid && latest.has_track_ids && latest.points.size() <= 4000 &&
        stamp <= latest_scan_ && latest_scan_ - stamp <= pair_window_)
      pair(latest, restore);
    return restore;
  }

private:
  using Time = std::uint64_t;
  static constexpr Time pair_window_ = 400000000ULL;
  static constexpr Time ownership_window_ = 3500000000ULL;
  using Id = std::uint32_t;
  struct Leaf {
    int x, y, z;
    bool operator==(const Leaf &v) const { return x == v.x && y == v.y && z == v.z; }
  };
  struct LeafHash {
    std::size_t operator()(const Leaf &k) const {
      return static_cast<std::uint32_t>(k.x) * 73856093u ^
             static_cast<std::uint32_t>(k.y) * 19349663u ^
             static_cast<std::uint32_t>(k.z) * 83492791u;
    }
  };
  struct Frame {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Time stamp = 0;
    Eigen::Isometry3d input_from_world;
    float inverse_leaf = 0;
    double guard = 0;
    std::unordered_map<int, std::vector<Leaf>> hits;
    Leaf leaf(const Eigen::Vector3d &world) const {
      // The tracking node voxelizes PointXYZ in INPUT coordinates before
      // applying its TF. Use the float floor convention of PCL VoxelGrid.
      const Eigen::Vector3f scaled =
          (input_from_world * world).cast<float>() * inverse_leaf;
      return {static_cast<int>(std::floor(scaled.x())),
              static_cast<int>(std::floor(scaled.y())),
              static_cast<int>(std::floor(scaled.z()))};
    }
  };
  struct Extent {
    Eigen::Vector3d lo = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
    Eigen::Vector3d hi = -lo;
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
    int count = 0;
    void add(const DynamicPoint &p) {
      lo = lo.cwiseMin(p.position);
      hi = hi.cwiseMax(p.position);
      velocity += p.velocity;
      ++count;
    }
    bool useful() const {return count >= 4 && (hi - lo).norm() >= .15;}
    double boundary(const Eigen::Vector3d &direction, bool high) const {
      double value = 0.;
      for (int j = 0; j < 3; ++j)
        value += direction(j) * (((direction(j) >= 0.) == high) ? hi(j) : lo(j));
      return value;
    }
  };
  struct Cell {
    double prior = 0.;
    Time since = 0, last_hit = 0, known_hit = 0, epoch = 0;
    Id id = 0;
    Eigen::Vector3d point = Eigen::Vector3d::Zero();
    Extent observed;
  };
  struct Track {
    Time epoch = 0, last = 0;
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
    bool moved_again = false;
  };
  using Leaves = std::unordered_map<Leaf, Id, LeafHash>;

  void discardFront() {
    const Frame &frame = frames_.front();
    // Every raw hit must be explained. If its corresponding tracked packet
    // was skipped, relinquish the claim and leave the occupied grid alone.
    for (const auto &entry : frame.hits) {
      auto it = cells_.find(entry.first);
      if (it != cells_.end() && it->second.since <= frame.stamp)
        cells_.erase(it);
    }
    frames_.pop_front();
  }

  void pair(const DynamicPointSnapshot &snapshot, std::vector<Restore> &restore)
  {
    const Time stamp = snapshot.stamp.toNSec();
    if (!stamp || stamp <= last_pair_) return;
    while (!frames_.empty() && frames_.front().stamp < stamp)
      discardFront();
    if (frames_.empty() || frames_.front().stamp != stamp) return;
    Frame &frame = frames_.front();
    Leaves leaves;
    std::unordered_map<Id, Extent> observed;
    for (const DynamicPoint &p : snapshot.points) {
      if (!p.position.allFinite() || !p.velocity.allFinite()) {
        reset();
        return;
      }
      const auto key = frame.leaf(p.position);
      auto where = leaves.emplace(key, p.track_id);
      if (!where.second && where.first->second != p.track_id)
        where.first->second = 0; // mixed tracker owners inside this leaf
      if (p.track_id) observed[p.track_id].add(p);
    }
    std::unordered_map<Id, Track> next;
    for (auto &entry : observed) {
      if (!entry.second.useful()) continue;
      entry.second.velocity /= entry.second.count;
      auto old = tracks_.find(entry.first);
      Track current;
      current.epoch = current.last = stamp;
      current.center = .5 * (entry.second.lo + entry.second.hi);
      current.velocity = entry.second.velocity;
      if (old != tracks_.end() && stamp - old->second.last <= pair_window_) {
        const Track &previous = old->second;
        current.epoch = previous.epoch;
        const double speed = current.velocity.norm(), old_speed = previous.velocity.norm();
        current.moved_again = speed >= .10 && old_speed >= .10 &&
            current.velocity.dot(previous.velocity) >= .75 * speed * old_speed &&
            (current.center - previous.center).dot(current.velocity) > .01 * speed;
      }
      next.emplace(entry.first, current);
    }
    tracks_.swap(next);

    for (const auto &entry : frame.hits) {
      auto it = cells_.find(entry.first);
      if (it == cells_.end() || it->second.since > stamp) continue;
      Cell &cell = it->second;
      Id owner = 0;
      for (const Leaf &key : entry.second) {
        const auto match = leaves.find(key);
        if (match == leaves.end() || !match->second || (owner && owner != match->second)) {
          owner = 0;
          break;
        }
        owner = match->second;
      }
      const auto track = tracks_.find(owner);
      if (track == tracks_.end() || (cell.id && (cell.id != owner || cell.epoch != track->second.epoch))) {
        cells_.erase(it);
        continue;
      }
      cell.id = owner;
      cell.epoch = track->second.epoch;
      cell.known_hit = stamp;
      cell.observed = observed.at(owner);
    }

    for (auto it = cells_.begin(); it != cells_.end();) {
      const Cell &c = it->second;
      if (!c.id || c.last_hit >= stamp) { ++it; continue; }
      const auto track = tracks_.find(c.id);
      if (track == tracks_.end() || track->second.epoch != c.epoch ||
          stamp - c.known_hit > ownership_window_) {
        it = cells_.erase(it);
        continue;
      }
      const Extent &now = observed.at(c.id);
      if (vacated(c, now, track->second, frame.guard)) {
        restore.push_back({it->first, c.prior});
        it = cells_.erase(it);
      } else {
        ++it;
      }
    }
    frames_.pop_front();
    last_pair_ = stamp;
  }

  static bool vacated(const Cell &c, const Extent &now, const Track &track,
                      double guard) {
    const double old_speed = c.observed.velocity.norm(), new_speed = now.velocity.norm();
    if (new_speed < .10 || (old_speed < .10 && !track.moved_again)) return false;
    // A measured surface on an already associated track can have a
    // dead-banded velocity. Two later consistent measurements, including a
    // measured center displacement, are required in that case.
    const Eigen::Vector3d direction = now.velocity / new_speed;
    if (old_speed >= .10 && direction.dot(c.observed.velocity) < .75 * old_speed)
      return false;
    const double rear = now.boundary(direction, false);
    // Both observed surface boundaries must advance. Losing the rear
    // returns alone does not demonstrate that a surface has translated.
    return rear > c.observed.boundary(direction, false) + guard &&
           now.boundary(direction,true) > c.observed.boundary(direction,true) + guard &&
           rear > c.point.dot(direction) + guard;
  }

  std::unordered_map<int, Cell> cells_;
  std::deque<Frame, Eigen::aligned_allocator<Frame>> frames_;
  std::unordered_map<Id, Track> tracks_;
  DynamicPointSnapshot future_;
  Time latest_scan_ = 0, last_pair_ = 0;
  bool enabled_ = false;
};

} // namespace plan_env
#endif
