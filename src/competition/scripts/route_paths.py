# -*- coding: utf-8 -*-
"""当前比赛用的路线1/路线2任务路线（mission、fix-point、view-teach、align-map 共用）。
routes/current_routes.json 存在就用它（run.sh finish-teach 重教后写入），否则用 11-20/11-23 版。"""
import json
import os

ROUTES = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'routes'))
CURRENT = os.path.join(ROUTES, 'current_routes.json')
DEFAULT_1 = os.path.join(ROUTES, 'route_1_reteach_20261120_tasks.yaml')
DEFAULT_2 = os.path.join(ROUTES, 'route_2_fused_20261123_tasks.yaml')


def current():
    if os.path.exists(CURRENT):
        with open(CURRENT) as stream:
            data = json.load(stream)
        return (os.path.join(ROUTES, data['route_1']), os.path.join(ROUTES, data['route_2']))
    return DEFAULT_1, DEFAULT_2


ROUTE_1, ROUTE_2 = current()

if __name__ == '__main__':
    import sys
    print(ROUTE_1 if sys.argv[1:] == ['1'] else ROUTE_2)
