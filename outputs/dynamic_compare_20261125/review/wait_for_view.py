#!/usr/bin/python3
"""Start visual replay once the RViz route and search displays have subscribed."""
import os
import sys
import time
from urllib.parse import urlsplit

import rosgraph

uri = rosgraph.get_master_uri()
if urlsplit(uri).port != 11476:
    sys.exit('请以专用回放主站 11476 启动，例如在 roslaunch 后加 -p 11476。')
master = rosgraph.Master('/remani_review_wait')
print('等待桌面 RViz 连上路线和搜索显示，随后自动播放。', flush=True)
while True:
    subscribers = dict(master.getSystemState()[1])
    route = set(subscribers.get('/review/remani_routes', []))
    search = set(subscribers.get('/remani_planner_node/kinoastar/path', []))
    if route & search:
        break
    time.sleep(.2)
os.execv(sys.argv[1], sys.argv[1:])
