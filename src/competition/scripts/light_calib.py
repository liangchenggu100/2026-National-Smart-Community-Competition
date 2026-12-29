#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""在灯前停车点框选灯箱；只读相机，不发布速度。"""
from __future__ import print_function

import argparse
import os

from mission_lights import calibrate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag', choices=('traffic_light_1', 'traffic_light_2'))
    parser.add_argument('--axis', choices=('vertical', 'horizontal'), default='vertical')
    parser.add_argument('--order', choices=('red,yellow,green', 'green,yellow,red'), default='red,yellow,green')
    parser.add_argument('--camera', default='/dev/video0')
    parser.add_argument('--image', help='改用一张已拍照片框选（优先用 runs/<场次>/raw/ 下的640×480原图），不打开相机')
    parser.add_argument('--route', type=int, choices=(1, 2),
                        help='只标定该路线上这盏灯的停车点（两条路线停点不同时用）；不写则改默认框')
    parser.add_argument('--config', default=os.path.join(os.path.dirname(__file__), '..', 'config', 'lights.yaml'))
    args = parser.parse_args()
    if not args.image:
        print('请保持车辆在地面灯前停车点、朝向与路线一致，框完整灯箱。')
    print('灯序沿上→下 / 左→右：%s' % args.order)
    print('已保存' if calibrate(args) else '已取消，未修改标定')


if __name__ == '__main__':
    main()
