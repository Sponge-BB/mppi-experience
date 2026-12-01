#!/usr/bin/env python3
"""实车录包时间线：每秒一行，汇总控制状态、底盘速度、跟踪器与规划器事件。只读。"""
import collections, glob, json, math, sys
import rosbag

D = sys.argv[1]
T0 = None
sec = collections.defaultdict(lambda: collections.defaultdict(list))
events = []
logs = []

def k(ts):
    return int(ts - T0)

topics = ["/mppi/status", "/odom", "/move_base_simple/goal", "/planning/finish",
          "/planning/safety_speed_limit", "/tracking_fault", "/planning/trajectory",
          "/planning/mppi_refresh_request", "/planning/mppi_base_obstruction",
          "/planning/dynamic_point_flow_state", "/planning/dynamic_point_flow_ttc",
          "/dynamic_obstacle_tracker/motion_qualified_track_count",
          "/dynamic_obstacle_tracker/confirmed_track_count",
          "/dynamic_obstacle_tracker/maximum_motion_qualified_speed",
          "/dynamic_obstacle_tracker/input_age", "/dynamic_obstacle_tracker/processing_ms",
          "/dynamic_obstacle_tracker/residual_point_count",
          "/dynamic_obstacle_tracker/suppressed_motion_track_count",
          "/dynamic_obstacle_tracker/perception_healthy",
          "/dynamic_points", "/piper_execution_state", "/rosout_agg", "/joint_ctrl_single"]
prev_fault = None
for p in sorted(glob.glob(D + "/core_*.bag")):
    with rosbag.Bag(p) as b:
        for t, m, ts in b.read_messages(topics=topics):
            s = ts.to_sec()
            if T0 is None:
                T0 = s
            c = sec[k(s)]
            if t == "/mppi/status":
                d = json.loads(m.data)
                c["state"].append(d.get("state"))
                c["mode"].append(d.get("mode"))
                if d.get("base_v") is not None:
                    c["cmd_v"].append(d["base_v"]); c["cmd_w"].append(d["base_w"])
                cdg = d.get("candidate_diagnostics") or {}
                if "planning_elapsed_ms" in cdg:
                    c["plan_ms"].append(cdg["planning_elapsed_ms"])
                ci = cdg.get("capture_inputs") or {}
                if "map_age_ms" in ci:
                    c["map_age"].append(ci["map_age_ms"])
                if ci.get("dynamic_age_ms") is not None:
                    c["dyn_age"].append(ci["dynamic_age_ms"])
                if d.get("external_min_gap") is not None:
                    c["gap"].append(d["external_min_gap"])
                if d.get("hold_reason"):
                    c["hold"].append(str(d["hold_reason"])[:40])
                if d.get("state") != "command_delivered":
                    events.append((s, "MPPI", d.get("state"), d.get("mode"), str(d.get("hold_reason"))[:60]))
            elif t == "/odom":
                tw = m.twist.twist
                c["v"].append(math.hypot(tw.linear.x, tw.linear.y)); c["w"].append(tw.angular.z)
                c["x"].append(m.pose.pose.position.x); c["y"].append(m.pose.pose.position.y)
            elif t == "/move_base_simple/goal":
                events.append((s, "GOAL", "%.2f,%.2f" % (m.pose.position.x, m.pose.position.y), "", ""))
            elif t == "/planning/finish":
                events.append((s, "FINISH", str(m.data), "", ""))
            elif t == "/planning/safety_speed_limit":
                events.append((s, "SPEEDLIM", "%.3f" % m.data, "", ""))
                c["lim"].append(m.data)
            elif t == "/tracking_fault":
                if m.data != prev_fault:
                    events.append((s, "TRACK_FAULT", str(m.data), "", ""))
                prev_fault = m.data
            elif t == "/planning/trajectory":
                events.append((s, "TRAJ", "", "", ""))
            elif t == "/planning/mppi_refresh_request":
                c["refresh"].append(1)
            elif t == "/planning/mppi_base_obstruction":
                c["obstr"].append(1)
            elif t == "/planning/dynamic_point_flow_state":
                c["flow"].append(m.data)
            elif t == "/planning/dynamic_point_flow_ttc":
                c["ttc"].append(m.data)
            elif t.endswith("motion_qualified_track_count"):
                c["mq"].append(m.data)
            elif t.endswith("confirmed_track_count"):
                c["conf"].append(m.data)
            elif t.endswith("maximum_motion_qualified_speed"):
                c["mqv"].append(m.data)
            elif t.endswith("input_age"):
                c["tin"].append(m.data)
            elif t.endswith("processing_ms"):
                c["tproc"].append(m.data)
            elif t.endswith("residual_point_count"):
                c["resid"].append(m.data)
            elif t.endswith("suppressed_motion_track_count"):
                c["supp"].append(m.data)
            elif t.endswith("perception_healthy"):
                c["healthy"].append(1 if m.data else 0)
            elif t == "/dynamic_points":
                c["dpts"].append(m.width * m.height)
            elif t == "/piper_execution_state":
                c["piper_stop"].append(1 if m.stop_latched else 0)
            elif t == "/joint_ctrl_single":
                c["jcmd"].append(1)
            elif t == "/rosout_agg":
                if m.level >= 4:  # WARN 及以上
                    logs.append((s, m.level, m.name, m.msg[:220]))

def mx(a): return max(a) if a else float("nan")
def mn(a): return min(a) if a else float("nan")
def avg(a): return sum(a) / len(a) if a else float("nan")

print("T0=%.3f" % T0)
print("t  v_max  w_max  cmdv_max  plan_ms_max map_age_max dyn_age_max gap_min  lim  mq_max conf dpts_max flow  ttc_min tin_max resid healthy states")
for t in sorted(sec):
    c = sec[t]
    st = collections.Counter(c["state"]); st.pop("command_delivered", None)
    md = collections.Counter(c["mode"])
    print("%3d %5.2f %5.2f %6.2f %7.1f %7.1f %7.1f %6.3f %5s %3s %3s %5s %5s %6s %5.2f %5s %s | %s | %s %s %s" % (
        t, mx(c["v"]), mx([abs(x) for x in c["w"]]), mx([abs(x) for x in c["cmd_v"]]),
        mx(c["plan_ms"]), mx(c["map_age"]), mx(c["dyn_age"]), mn(c["gap"]),
        ("%.2f" % mn(c["lim"])) if c["lim"] else "", mx(c["mq"]) if c["mq"] else "",
        mx(c["conf"]) if c["conf"] else "", mx(c["dpts"]) if c["dpts"] else "",
        ",".join(str(x) for x in sorted(set(c["flow"]))), ("%.2f" % mn(c["ttc"])) if c["ttc"] else "",
        mx(c["tin"]), mx(c["resid"]) if c["resid"] else "",
        ("%.0f%%" % (100 * avg(c["healthy"]))) if c["healthy"] else "",
        dict(st), dict(md.most_common(2)), ("refresh%d" % len(c["refresh"])) if c["refresh"] else "",
        ("obstr%d" % len(c["obstr"])) if c["obstr"] else ""))
print("\n=== EVENTS (MPPI 非交付状态合并连续重复)")
last = None
for e in events:
    key = e[1:4]
    if key == last and e[1] == "MPPI":
        continue
    last = key
    print("%7.2f %-12s %s %s %s" % (e[0] - T0, e[1], e[2], e[3], e[4]))
print("\n=== WARN/ERROR 日志（同节点同前缀合并）")
seen = collections.Counter()
for s, lv, name, msg in logs:
    key = (name, msg[:50])
    seen[key] += 1
    if seen[key] <= 2:
        print("%7.2f L%d %s: %s" % (s - T0, lv, name, msg))
print("\n=== 日志类别计数")
for (name, pre), n in seen.most_common(40):
    print("%5d %s: %s" % (n, name, pre))
