# -*- coding: utf-8 -*-
"""独立巡航的观察动作编排；只生成转头/零速等待，不加载相机或识别。"""
from __future__ import division, print_function

import math

import omni_core as core


WAIT_SECONDS = 1.0
NEAR_DISTANCE = 0.03
TRAFFIC_LIGHT_TASKS = ('traffic_light_1', 'traffic_light_2')
OBSERVATION_TURN_LIMIT = math.radians(10.0)
# 11-26 测试用：只做这些识别任务（None=全部）；其他任务点照常停车/走路线，但不转向观察、不拍照、不等灯
ONLY_TASKS = None


ALL_TASK_NAMES = frozenset(['traffic_light_1', 'traffic_light_2', 'sign', 'meter', 'trash', 'building_A',
                            'building_B', 'building_C', 'building_D', 'bike_area', 'bike_area_1', 'bike_area_2']
                           + ['street_%s_%d' % (s, n) for s in 'AB' for n in (1, 2, 3)]
                           + ['plate_%d' % n for n in (1, 2, 3)])


def skipped(task):
    return ONLY_TASKS is not None and task not in ONLY_TASKS


def _finite_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError('观察角度必须是有限数字')
    if math.isnan(number) or math.isinf(number):
        raise ValueError('观察角度必须是有限数字')
    return number


def _copy(point):
    return core.Waypoint(point.x, point.y, point.yaw, point.stop, point.tag,
                         dict(point.info), point.reverse)


def _heading(a, b):
    return math.atan2(b.y - a.y, b.x - a.x)


class TaskPlan(object):
    def __init__(self, points, stops):
        self.points = points
        self.legs = core.split_legs(points)
        self.stops = stops
        self.wait_count = sum(action['kind'] == 'wait'
                              for stop in stops for action in stop['actions'])
        if len(self.legs) != len(stops):
            raise ValueError('观察停车与导航分段数量不一致')


def build_plan(source):
    """近于3cm的逻辑点共用位置，保留各点动作及先后；纯拐点继续交给跟踪器。"""
    if len(source) < 2:
        raise ValueError('任务路线至少需要两个点')
    for index, point in enumerate(source):
        if point.info.get('logical_id') != index:
            raise ValueError('任务路线缺少连续logical_id；先核对教点与任务介绍')
        views = point.info.get('task_views', [])
        if not isinstance(views, list):
            raise ValueError('task_views必须是列表')
        for view in views:
            if not isinstance(view, dict) or not view.get('task'):
                raise ValueError('每个观察方向需要task名称')
            if abs(_finite_number(view.get('offset_deg'))) > 180:
                raise ValueError('观察方向应在到达方向的±180度内')

    groups = []
    for index, point in enumerate(source):
        if groups and math.hypot(point.x - groups[-1][0][1].x,
                                 point.y - groups[-1][0][1].y) < NEAR_DISTANCE:
            groups[-1].append((index, point))
        else:
            groups.append([(index, point)])
    if len(groups) < 2 or len(groups[0]) != 1 or len(groups[-1]) != 1:
        raise ValueError('起终点需要独立位置，请先核对原始路线')

    by_name = {p.info.get('point_name'): p for p in source if p.info.get('point_name')}

    def reference_heading(view):
        """11-26：观察方向按地图里一条参考路段（如停车区那一排：bike→bike_2）取绝对朝向，
        不跟着"上一点→本点"的到达方向走（bike 点到达方向是 building_B→bike 的18cm短段，-64.7°，
        右转90°后斜了约25°）。返回弧度或 None。"""
        names = view.get('reference_points')
        if not names:
            return None
        if len(names) != 2 or names[0] not in by_name or names[1] not in by_name:
            raise ValueError('reference_points 需要两个存在的 point_name：%r' % (names,))
        return _heading(by_name[names[0]], by_name[names[1]])

    points, stops = [], []
    for group_index, group in enumerate(groups):
        point = _copy(group[0][1])
        previous = groups[max(0, group_index - 1)][0][1]
        following = groups[min(len(groups) - 1, group_index + 1)][0][1]
        incoming = _heading(previous, point) if group_index else _heading(point, following)
        if group_index and point.reverse:
            incoming = core.wrap(incoming + math.pi)        # 倒车到达：车头朝来路
        outgoing = _heading(point, following) if group_index + 1 < len(groups) else incoming
        if group_index + 1 < len(groups) and following.reverse:
            outgoing = core.wrap(outgoing + math.pi)        # 下一段倒车：在本点先把车尾对准下一点（11-24 倒车入库）
        has_views = any(p.info.get('task_views') for _, p in group)
        is_last = group_index == len(groups) - 1
        point.stop = has_views or is_last or any(p.stop or p.info.get('turnaround') for _, p in group)
        point.info['action'] = 'stop' if point.stop else 'pass'
        # 观察角度以停稳后的实际到达朝向为基准，避免每个停点额外做几度的微转。
        point.yaw = incoming if group_index == 0 else None
        if is_last and not point.reverse and point.info.get('park_face_previous'):
            point.yaw = _heading(point, previous)
        points.append(point)
        if not point.stop or group_index == 0:
            continue

        stop = {'point_ids': [i for i, _ in group], 'actions': [],
                'arrival_yaw_deg': math.degrees(incoming)}
        actions = stop['actions']
        light_waits = []
        base = incoming
        relative_to_arrival = True

        def add_turn(start, delta, point_id, purpose, relative, continuous=False, allow_small_residual=False):
            # 将180度拆成同向的两个90度，避免角度环绕/定位噪声选错旋转方向。
            wide_turn = abs(delta) > math.radians(135)
            steps = 2 if wide_turn and not continuous else 1
            if abs(delta) < 1e-8:
                return
            for part in range(1, steps + 1):
                actions.append({'kind': 'turn', 'point_id': point_id,
                                'yaw_deg': math.degrees(core.wrap(start + delta * part / steps)),
                                'purpose': purpose, 'arrival_relative': relative})
                if allow_small_residual:
                    actions[-1]['allow_small_residual'] = True
            if wide_turn and continuous:
                actions[-1]['turn_direction'] = 1 if delta > 0 else -1

        for member_index, (point_id, original) in enumerate(group):
            offset = 0.0
            for view in original.info.get('task_views', []):
                task = view['task']
                wait = {'kind': 'wait', 'point_id': point_id, 'task': task,
                        'seconds': WAIT_SECONDS, 'placeholder': True}
                if task in TRAFFIC_LIGHT_TASKS:
                    light_waits.append(wait)
                    continue
                target_offset = math.radians(_finite_number(view['offset_deg']))
                reference = reference_heading(view)
                if reference is None:
                    add_turn(base + offset, target_offset - offset, point_id, task,
                             relative_to_arrival, view.get('continuous_turn', False), allow_small_residual=True)
                else:
                    # 地图绝对朝向 = 参考路段方向 + offset；实际到达偏多少，这一转就补多少
                    target_offset = core.wrap(reference + target_offset - base)
                    add_turn(base + offset, target_offset - offset, point_id, task,
                             False, view.get('continuous_turn', False), allow_small_residual=True)
                    actions[-1]['reference_points'] = list(view['reference_points'])
                offset = target_offset
                actions.append(wait)
            path_turn = original.info.get('path_turn') or original.info.get('turnaround')
            next_member = group[member_index + 1][1] if member_index + 1 < len(group) else None
            if (offset and not path_turn and next_member is not None and
                    next_member.info.get('turnaround') and not next_member.info.get('task_views')):
                base += offset
                continue
            if offset and next_member is None and not path_turn:
                # 最后一次复位直接对准后续道路，避免先复位再补一个很小的角度。
                # 短路段/停车位置误差会使到达车头与后续道路相差数度。
                add_turn(base + offset, core.wrap(outgoing - base - offset), point_id, '复位到行驶方向', False,
                         allow_small_residual=not (following.reverse or is_last))
                base = outgoing
                relative_to_arrival = False
            else:
                add_turn(base + offset, -offset, point_id, '复位', relative_to_arrival,
                         allow_small_residual=not (following.reverse or is_last))
            if path_turn:
                add_turn(base, core.wrap(outgoing - base), point_id, '路径转向', False,
                         original.info.get('continuous_turn', False))
                base = outgoing
                relative_to_arrival = False
        if light_waits:
            if not is_last:
                actions.append({'kind': 'turn', 'point_id': light_waits[0]['point_id'],
                                'yaw_deg': math.degrees(outgoing), 'arrival_relative': False,
                                'purpose': '判灯前对准下一路点', 'target_xy': [following.x, following.y],
                                'target_reverse': following.reverse})
                base = outgoing
            actions.extend(light_waits)
        point.info['departure_yaw_deg'] = math.degrees(base)
        stops.append(stop)
    if not stops or not any(stop['actions'] for stop in stops):
        raise ValueError('路线没有观察动作，不能启用--task-stops')
    return TaskPlan(points, stops)


def describe(plan):
    print('    已启用观察动作试跑：%d次识别占位，每次停稳后零速等待%.1fs；不打开相机' % (
        plan.wait_count, WAIT_SECONDS))
    print('    本轮固定线路，不按占位结果判灯或选路。')
    for index, stop in enumerate(plan.stops):
        tasks = [a['task'] for a in stop['actions'] if a['kind'] == 'wait']
        path_turn = any(a['kind'] == 'turn' and a.get('purpose') == '路径转向'
                        for a in stop['actions'])
        label = ', '.join(tasks) if tasks else ('路径掉头' if path_turn else '最终停车')
        align = next((a for a in stop['actions'] if 'target_xy' in a), None)
        if align:
            label += '（先对准下一路点 %.1f°，再等灯）' % align['yaw_deg']
        print('    第%d段终点：逻辑点%s，%s' % (
            index + 1, '/'.join(str(i) for i in stop['point_ids']),
            label))


SIDE_SIGN_POINT = 'a3_corner'      # 路线1逻辑点5：路线1在此左转进中间道
SIDE_SIGN_OFFSET_DEG = 90          # 左转90°看中间道入口


def add_side_sign_check(route1, route2):
    """11-28 用户：比赛必须识别到指示牌。逻辑点4朝前没看到牌（走路线2）时，牌一定在
    路线1逻辑点5（a3_corner）左转90°方向（国赛说明第8页右图：牌立在中间道入口）。
    在路线2的禁行牌点之后插入一个观察点：开到该点 → 左转90°识别一次禁行牌 →
    无论结果都右转回正，继续路线2直行。只改内存中的路线，不改路线文件；
    后续点的 logical_id 依次加1（日志里的编号随之后移）。已有该点或缺参考点时原样返回。"""
    names = [p.info.get('point_name') for p in route2]
    if 'sign_side' in names or 'sign' not in names:
        return route2
    corner = next((p for p in route1 if p.info.get('point_name') == SIDE_SIGN_POINT), None)
    if corner is None:
        raise ValueError('路线1没有 %s 点，无法加禁行牌侧向复查' % SIDE_SIGN_POINT)
    index = names.index('sign')
    info = {'point_name': 'sign_side', 'tag': 'sign', 'action': 'pass',
            'position_source': 'route_1_%s' % SIDE_SIGN_POINT,
            'task_views': [{'task': 'sign', 'offset_deg': SIDE_SIGN_OFFSET_DEG}]}
    extra = core.Waypoint(corner.x, corner.y, None, False, 'sign', info)
    result = [_copy(p) for p in route2[:index + 1]] + [extra] + [_copy(p) for p in route2[index + 1:]]
    for logical_id, point in enumerate(result):
        point.info['logical_id'] = logical_id
    return result


def sign_branch(plan1, plan2):
    """两条任务路线在禁行牌处分岔：返回 (分岔段序号, 该停点中 sign 动作的序号)。
    要求分岔前各段导航点、各停点动作完全相同，分岔停点到 sign 动作为止也相同。"""
    for index, stop in enumerate(plan1.stops):
        actions = [a for a in stop['actions']]
        for k, action in enumerate(actions):
            if action['kind'] == 'wait' and action['task'] == 'sign':
                if len(plan2.stops) <= index or len(plan2.legs) <= index:
                    raise ValueError('路线2比分岔点短')
                for i in range(index + 1):
                    a, b = plan1.legs[i], plan2.legs[i]
                    if len(a) != len(b) or any(math.hypot(p.x - q.x, p.y - q.y) > 0.01 for p, q in zip(a, b)):
                        raise ValueError('两条路线第%d段导航点不同，不能在禁行牌处分岔' % (i + 1))
                for i in range(index):
                    if plan1.stops[i]['actions'] != plan2.stops[i]['actions']:
                        raise ValueError('两条路线第%d段停点动作不同' % (i + 1))
                if plan1.stops[index]['actions'][:k + 1] != plan2.stops[index]['actions'][:k + 1]:
                    raise ValueError('两条路线在禁行牌停点识别前的动作不同')
                return index, k
    raise ValueError('路线1没有 sign 观察动作')


def execute_stop(driver, stop, records, announce=None, recognizer=None, first=0, last=None, arrived_yaw=None):
    """first/last：只执行 actions[first:last]（禁行牌选路时分两次执行同一停点）；
    arrived_yaw：两次执行共用同一个到达朝向。"""
    if first or last is not None:
        stop = dict(stop, actions=stop['actions'][first:last])
        if not stop['actions']:
            return True
    """完成一个停点的动作；records先挂入外层日志，中断也保留已完成的部分。
    recognizer=None 时每个任务空等1秒（占位）；否则真实拍照/等灯（task_recognition.Recognizer）。"""
    if announce is None:
        announce = print
    if recognizer is not None and recognizer.over_time() and not any(
            a['kind'] == 'wait' and a['task'].startswith('traffic_light') for a in stop['actions']):
        # 超过280s：跳过本点观察转向和拍照，直接开往下一段（下一段起步会自动对准方向）
        for action in stop['actions']:
            if action['kind'] == 'wait':
                recognizer.act(driver, action['task'], [])
        announce('    超时跳过本点观察：%s' % ', '.join(
            a['task'] for a in stop['actions'] if a['kind'] == 'wait'))
        return True
    pose = driver.pose()
    if pose is None:
        raise RuntimeError('观察动作开始时没有定位')
    if arrived_yaw is None:
        arrived_yaw = pose[2]
    arrival_delta = core.wrap(arrived_yaw - math.radians(stop['arrival_yaw_deg']))
    for action in stop['actions']:
        if (action['kind'] == 'wait' and skipped(action['task'])) or (
                action['kind'] == 'turn' and skipped(action.get('purpose', '')) and
                action.get('purpose') in ALL_TASK_NAMES):
            continue                            # --only-tasks：跳过这项识别（和它的观察转向）
        entry = dict(action)
        entry.update(ok=False, samples=[])
        records.append(entry)
        if action['kind'] == 'turn':
            target = core.wrap(math.radians(action['yaw_deg']) +
                               (arrival_delta if action['arrival_relative'] else 0))
            already_aligned = False
            if 'target_xy' in action:
                stopped_pose = driver.pose()
                if stopped_pose is None:
                    raise RuntimeError('判灯前对准下一路点时没有定位')
                dx = action['target_xy'][0] - stopped_pose[0]
                dy = action['target_xy'][1] - stopped_pose[1]
                if math.hypot(dx, dy) >= NEAR_DISTANCE:
                    target = core.wrap(math.atan2(dy, dx) + (math.pi if action['target_reverse'] else 0))
                params = getattr(driver, 'params', None) or core.DriveParams()
                already_aligned = abs(core.wrap(target - stopped_pose[2])) < params.align_threshold
            entry['actual_target_yaw_deg'] = math.degrees(target)
            entry['arrival_yaw_deg'] = math.degrees(arrived_yaw)
            if already_aligned:
                announce('    点%d：已对准下一路点，无需原地转向' % action['point_id'])
                entry.update(ok=True, elapsed=0.0, already_aligned=True)
                continue
            announce('    点%d：%s，对准%.1f°并停稳' % (
                action['point_id'], action['purpose'], math.degrees(target)))
            turn_options = {}
            if 'turn_direction' in action:
                turn_options['turn_direction'] = action['turn_direction']
            if action.get('allow_small_residual'):
                turn_options['turn_fallback_tolerance'] = OBSERVATION_TURN_LIMIT
            result = driver.turn_to(target, record=entry['samples'], **turn_options)
            if 'accepted_turn_error_deg' in result:
                announce('      补转%d次，停稳后仍偏%.3f°，在观察动作容许范围内，继续' % (
                    result['turn_corrections'], result['accepted_turn_error_deg']))
        elif recognizer is not None:
            announce('    点%d：%s，拍照识别' % (action['point_id'], action['task']))
            result = recognizer.act(driver, action['task'], entry['samples'])
        else:
            announce('    点%d：%s，识别占位等待1秒' % (action['point_id'], action['task']))
            result = driver.hold(action['seconds'], record=entry['samples'])
            if result.get('reseed_shift'):
                announce('      停稳重定位修正 %.1fcm / %.2f°' % tuple(result['reseed_shift']))
        entry.update(result)
        if not result['ok']:
            announce('    动作失败，停车：%s' % result.get('reason', ''))
            return False
    return True
