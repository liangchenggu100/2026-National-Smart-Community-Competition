#!/usr/bin/env bash
# 站房温湿度两个指针单独测试（不需要 ROS、不动车）：bash /home/mowen/newznzc_ws/meter_labeling/live_dial.sh [--camera /dev/video0]
exec python3 -B /home/mowen/newznzc_ws/meter_labeling/dial_reader.py live "$@"
