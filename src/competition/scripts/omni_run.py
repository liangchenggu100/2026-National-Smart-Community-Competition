#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""按路线文件跑一遍：遇到停车点停稳、停留 --pause 秒（模拟拍照），再继续。

    bash src/competition/run.sh run src/competition/routes/xxx.yaml [--speed 0.25] [--turn 0.8] [--pause 1]
    --dry-run 只打印路线分段，不连 ROS
Ctrl+C 随时停车。
"""
from __future__ import division, print_function

import argparse
import json
import math
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import omni_core as core  # noqa: E402
import cruise_tasks  # noqa: E402
from mission_io import display  # noqa: E402

# 测试时用环境变量 COMPETITION_LOG_DIR 改到临时目录，避免混进（或误删）实车记录
LOG_DIR = os.environ.get('COMPETITION_LOG_DIR') or os.path.join(HERE, '..', 'logs')


def describe(points, legs):
    print('路线共 %d 个点，%d 段（按停车点切分）：' % (len(points), len(legs)))
    for i, leg in enumerate(legs):
        length = sum(math.hypot(b.x - a.x, b.y - a.y) for a, b in zip(leg, leg[1:]))
        print('  第%d段  %d 个点  %.2fm  终点 %r' % (i + 1, len(leg) - 1, length, leg[-1]))


def save_run(run):
    if not os.path.isdir(LOG_DIR):
        os.makedirs(LOG_DIR)
    # 同一秒内多次运行也保留独立文件，不覆盖实车记录。
    fd, path = tempfile.mkstemp(prefix=time.strftime('%Y%m%d_%H%M%S_'),
                                suffix='_run.json', dir=LOG_DIR)
    with os.fdopen(fd, 'w') as stream:
        json.dump(run, stream)
    print('记录：' + os.path.abspath(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('route')
    defaults = core.DriveParams()
    parser.add_argument('--speed', type=float, default=defaults.max_speed, help='最高线速度，m/s')
    parser.add_argument('--turn', type=float, default=defaults.rotate_speed,
                        help='原地转向最高角速度，rad/s；不改变直行纠偏角速度')
    parser.add_argument('--low-speed-steer', action='store_true',
                        help='本轮试用地面0.35m/s、0.17rad/s比例：偏行速度上限0.35，低速同比收紧纠偏')
    parser.add_argument('--slow-cross-cm', type=float, default=defaults.slow_cross * 100,
                        help='横偏超过此厘米数时限制线速（默认 %(default)g cm）')
    parser.add_argument('--settle-turns', action='store_true',
                        help='每次原地转向后停稳复核，偏差超过3度原地补转，失败停车')
    parser.add_argument('--task-stops', action='store_true',
                        help='按路线观察方向停车/转头/逐任务空等1秒；不调用相机或识别')
    parser.add_argument('--recognize', action='store_true',
                        help='真实识别：到点拍3帧交给后台 task_worker；红绿灯等绿；结束输出比赛格式汇总（含 --task-stops）')
    parser.add_argument('--camera', default='/dev/video0', help='RGB 相机；编号变了会自动查找')
    parser.add_argument('--mute', action='store_true', help='不播报')
    parser.add_argument('--route-2', help='路线2任务路线：在禁行牌处，有牌走本路线、无牌转入路线2')
    parser.add_argument('--force-route', type=int, choices=(1, 2),
                        help='不按禁行牌，强制走路线1或2（测试路线2用 --force-route 2）')
    parser.add_argument('--pause', type=float, default=1.0, help='每个中间停车点停留秒数')
    parser.add_argument('--from-leg', type=int, default=1, help='从第几段开始（车须在该段起点）')
    parser.add_argument('--to-leg', type=int, default=0, help='跑到第几段为止（默认跑完）')
    parser.add_argument('--latency', type=float, default=defaults.latency,
                        help='行驶中指令生效的预测时长(s)，须有实车数据才调整')
    parser.add_argument('--no-relocalize', action='store_true',
                        help='停稳时不请求 AMCL 原地重新匹配（默认请求，见方案4.1）')
    parser.add_argument('--stop-at-view', metavar='TASK',
                        help='开到该任务的观察点、转到观察方向后停住退出（不拍照不复位），给采样用，如 meter')
    parser.add_argument('--only-tasks', help='测试用：只做这些识别任务（逗号分隔，如 sign,bike_area_1,bike_area_2），其他点只走不识别')
    parser.add_argument('--yes', action='store_true', help='不等回车直接开始')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--show', action='store_true', help='只在 RViz 显示路线，不动车，Ctrl+C 退出')
    args = parser.parse_args()
    if args.only_tasks:
        cruise_tasks.ONLY_TASKS = frozenset(t.strip() for t in args.only_tasks.split(',') if t.strip())
        print('本轮只做识别：%s（其他识别点只走不识别）' % ', '.join(sorted(cruise_tasks.ONLY_TASKS)))

    if not 0.05 <= args.speed <= 0.45:
        sys.exit('速度应在 0.05–0.45 m/s')
    if not defaults.rotate_min <= args.turn <= 1.5:
        sys.exit('原地转速应在 %.2f–1.50 rad/s' % defaults.rotate_min)
    if not args.slow_cross_cm > 0 or math.isinf(args.slow_cross_cm):
        parser.error('--slow-cross-cm 必须为有限正数')
    params = core.DriveParams(max_speed=args.speed, rotate_speed=args.turn, latency=args.latency,
                              slow_cross=args.slow_cross_cm / 100.0)
    args.task_stops = args.task_stops or args.recognize
    params.settle_turns = args.settle_turns or args.task_stops
    if args.low_speed_steer:
        # 11-12 用户地面对照：约0.35m/s可避免0.14/0.17组合下的短暂停轮。
        # 保留停车接近速度与实测延迟；此比例是待整段实车复核的试跑设置。
        params.slow_speed = 0.35
        params.drive_wz_per_v = 0.17 / 0.35
        params.drive_wz_offset = 0.0
        params.steer_predict_motion = True
    source_points = core.load_route(args.route)
    try:
        plan = cruise_tasks.build_plan(source_points) if args.task_stops else None
    except ValueError as exc:
        parser.error(str(exc))
    plan2, branch = None, None
    if args.route_2 and plan:
        # 11-28：路线2（4号点朝前无牌）在原5号点左转90°再识别一次禁行牌，再回正直行
        plan2 = cruise_tasks.build_plan(cruise_tasks.add_side_sign_check(
            source_points, core.load_route(args.route_2)))
        try:
            branch = cruise_tasks.sign_branch(plan, plan2)
        except ValueError as exc:
            parser.error('路线2不能与路线1在禁行牌处合并：%s' % exc)
        if args.force_route == 2:
            plan, plan2, branch = plan2, None, None
            print('强制走路线2：%s' % args.route_2)
        elif args.force_route == 1:
            plan2, branch = None, None
            print('强制走路线1')
        else:
            print('路线融合：前%d段两条路线相同；第%d段禁行牌处有牌继续路线1，无牌转入路线2（%s）' % (
                branch[0] + 1, branch[0] + 1, os.path.basename(args.route_2)))
    geometry_routes = [args.route]
    if args.route_2 and args.force_route != 1:
        geometry_routes.append(args.route_2)
    if args.route_2 and args.force_route == 2:
        geometry_routes = [args.route_2]
    unreviewed_long_segments = []
    for route_path in geometry_routes:
        try:
            long_segments = core.inspect_long_route_segments(route_path)
        except (IOError, ValueError) as exc:
            parser.error('路线几何审核失败（%s）：%s' % (route_path, exc))
        for segment in long_segments:
            state = '已复核' if segment['reviewed'] else '未复核，禁止行驶'
            label_from = '逻辑点%d' % segment['from_id']
            label_to = '逻辑点%d' % segment['to_id']
            print('路线几何审核 [%s]：%s→%s %.2fm（阈值 %.1fm，%s）' % (
                os.path.basename(route_path), label_from, label_to,
                segment['distance_m'], core.ROUTE_LONG_HOP_REVIEW_THRESHOLD_M, state))
            if not segment['reviewed']:
                unreviewed_long_segments.append((route_path, segment))
    if unreviewed_long_segments and not args.show:
        print('长跨段未通过安全审核：先用 run.sh show 只看路线；确认实地转弯点，'
              '补采后再 dry-run。确属已验证长直道时，须在路线 YAML 的 '
              'reviewed_long_segments 中写入端点逻辑编号、原坐标及复核证据。', file=sys.stderr)
        sys.exit(2)
    points = plan.points if plan else source_points
    legs = plan.legs if plan else core.split_legs(points)
    if plan:
        print('原始%d个逻辑点，近邻任务共用后%d个导航位置（原始坐标保留）' % (
            len(source_points), len(points)))
    describe(points, legs)
    print('本轮参数：最高线速度 %.2fm/s，原地转速上限 %.2frad/s（%.1f°/s）' % (
        params.max_speed, params.rotate_speed, math.degrees(params.rotate_speed)))
    print('    加/减速度 %.2f/%.2fm/s²，接近停点 %.2fm/s，直行纠偏上限 %.2frad/s；预测时长 %.2fs' % (
        params.accel, params.decel, params.approach_speed, params.max_drive_wz, params.latency))
    if args.low_speed_steer:
        print('    已启用低速纠偏试跑：预测横偏>%.1fcm时速度上限 %.2fm/s，|wz|≤min(%.2f, %.3f×|vx|)；20Hz，预测1s行进及转向' % (
            params.slow_cross * 100, min(params.max_speed, params.slow_speed),
            params.max_drive_wz, params.drive_wz_per_v))
    if params.settle_turns:
        print('    已启用转后停稳复核：目标误差≤%.1f°，最多补转%d次' % (
            math.degrees(params.turn_yaw_tolerance), params.turn_correction_limit))
        if plan:
            print('    观察转向及复位：补转用完仍偏但≤%.1f°可继续；其余转后复核保持原判定' % (
                math.degrees(cruise_tasks.OBSERVATION_TURN_LIMIT)))
    if plan:
        cruise_tasks.describe(plan)
    if not 1 <= args.from_leg <= len(legs):
        sys.exit('--from-leg 超出范围')
    if args.to_leg < 0 or args.to_leg > len(legs):
        sys.exit('--to-leg 超出范围')
    last_leg = args.to_leg or len(legs)
    if args.from_leg > last_leg:
        sys.exit('--from-leg 不能大于 --to-leg')
    print('本轮运行第%d–%d段。' % (args.from_leg, last_leg))
    if args.dry_run:
        return

    import rospy
    from omni_ros import OmniDriver
    rospy.init_node('omni_run', disable_signals=True)  # Ctrl+C 走 KeyboardInterrupt，先停车再退出
    if args.show:
        from omni_ros import RouteView
        view = RouteView()
        print('RViz 中显示路线（蓝箭头=通过点，红箭头=停车点）。只显示、不发速度。Ctrl+C 退出。')
        while not rospy.is_shutdown():
            view.show_route(points)   # 定时重发，RViz 重开也能看到
            time.sleep(2.0)
        return
    driver = OmniDriver(params)
    driver.relocalize_on_stop = not args.no_relocalize
    driver.show_route(points)
    print('等待定位/雷达/里程计 ...')
    driver.wait_ready()
    time.sleep(0.5)
    driver.check_exclusive()

    first = legs[args.from_leg - 1][0]
    pose = driver.pose()
    distance = math.hypot(first.x - pose[0], first.y - pose[1])
    first_yaw = first.yaw
    if plan and first_yaw is None:
        first_yaw = math.radians(first.info['departure_yaw_deg'])
    yaw_diff = 0.0 if first_yaw is None else abs(math.degrees(core.wrap(first_yaw - pose[2])))
    print('当前位置 (%.3f, %.3f, %.1f°)，离本段起点 %.1fcm，朝向差 %.1f°' % (
        pose[0], pose[1], math.degrees(pose[2]), distance * 100, yaw_diff))
    if distance > 0.30 or yaw_diff > 30:
        sys.exit('离起点太远（>30cm 或 >30°）。把车放到起点并在 RViz 用 2D Pose Estimate 对齐后再运行。')
    recognizer = None
    if args.recognize:
        # 先开相机、启动识别进程并加载完模型，再等回车发车，计时不含加载时间
        import task_recognition
        recognizer = task_recognition.Recognizer(args.route, camera=args.camera, mute=args.mute,
                                                 light_tags=cruise_tasks.TRAFFIC_LIGHT_TASKS)
        if args.force_route == 2:
            recognizer.route = 2
        try:
            recognizer.wait_ready()
        except Exception:
            recognizer.abort()
            raise
    if not args.yes:
        try:
            reader = raw_input if sys.version_info[0] == 2 else input  # noqa: F821
            reader('确认 RViz 里激光与地图贴合、路线显示正确后，按回车开始（Ctrl+C 取消）')
        except (KeyboardInterrupt, EOFError):
            driver.stop()
            if recognizer is not None:
                recognizer.abort()
            print('\n已取消，未开始行驶，已发送零速')
            rospy.signal_shutdown('用户在开始前取消巡航')
            return

    run = {'route': os.path.abspath(args.route), 'speed': args.speed, 'turn': args.turn,
           'low_speed_steer': args.low_speed_steer,
           'settle_turns': params.settle_turns, 'task_stops': args.task_stops,
           'latency': args.latency, 'params': vars(params).copy(),
           'points': [point.to_dict() for point in source_points],
           'from_leg': args.from_leg, 'to_leg': args.to_leg, 'pause': 0.0 if plan else args.pause,
           'started_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'legs': []}
    if plan:
        run['task_plan'] = plan.stops
        if plan2 is not None:
            run['task_plan_route_2'] = plan2.stops
            run['route_2'] = os.path.abspath(args.route_2)
        run['navigation_points'] = [point.to_dict() for point in points]
    if recognizer is not None:
        run['recognition_dir'] = recognizer.store.directory
    t_start = time.time()
    if recognizer is not None:
        recognizer.started_at = t_start          # 300s 从发车算起
    ok = True
    departure_yaw_tolerance = None
    try:
        index = args.from_leg - 1
        while index < last_leg:
            leg = legs[index]
            record = []
            driver.show_route(points, points.index(leg[-1]))
            print('第%d段 → %r' % (index + 1, leg[-1]))
            entry = {'leg': index + 1, 'tag': leg[-1].tag, 'ok': False, 'samples': record,
                     'params': vars(params).copy()}
            run['legs'].append(entry)  # 先挂入逐帧数据，Ctrl+C也能保存已跑的部分。
            if departure_yaw_tolerance is None:
                result = driver.drive(leg[1:], record=record)
            else:
                entry['departure_yaw_tolerance_deg'] = math.degrees(departure_yaw_tolerance)
                result = driver.drive(leg[1:], record=record, departure_yaw_tolerance=departure_yaw_tolerance)
                departure_yaw_tolerance = None
            entry.update(result)
            entry['navigation_ok'] = bool(result['ok'])
            if result['ok']:
                print('    完成  用时 %.1fs  到位误差 %.1fcm / %.1f°  被挡 %.1fs' % (
                    result['elapsed'], result['xy_error_cm'], result['yaw_error_deg'], result['blocked_s']))
            else:
                print('    失败  用时 %.1fs  距当前目标 %.1fcm / 当前方向误差 %.1f°  被挡 %.1fs  %s' % (
                    result['elapsed'], result['xy_error_cm'], result.get('heading_error_deg', result['yaw_error_deg']),
                    result['blocked_s'], result.get('reason', '')))
            print('    滑行校准：直行 %.2fs  转向 %.2fs' % (params.extra_linear, params.extra_rotate))
            if not result['ok'] or rospy.is_shutdown():
                ok = False
                break
            if plan:
                entry['actions'] = []
                if branch is not None and index == branch[0]:
                    # 禁行牌停点：先做到识别为止，按结果选路线，再做所选路线该停点剩余动作
                    arrived = driver.pose()[2]
                    done = cruise_tasks.execute_stop(driver, plan.stops[index], entry['actions'], recognizer=recognizer,
                                                     last=branch[1] + 1, arrived_yaw=arrived)
                    found = getattr(recognizer, 'sign_found', None)
                    use_route_2 = done and found is False
                    if use_route_2:
                        plan, points, legs = plan2, plan2.points, plan2.legs
                        last_leg = args.to_leg or len(legs)
                    choice = 2 if use_route_2 else 1
                    run['route_choice'] = {'route': choice, 'sign_found': found}
                    display(u'    >>> 选路：走路线%d（剩余%d段）' % (choice, last_leg - index - 1))
                    if recognizer is not None:
                        recognizer.route = choice
                        recognizer.store.event('route_choice', route=choice, sign_found=found)
                    driver.show_route(points)
                    done = done and cruise_tasks.execute_stop(driver, plan.stops[index], entry['actions'],
                                                              recognizer=recognizer, first=branch[1] + 1,
                                                              arrived_yaw=arrived)
                    branch = None
                else:
                    actions = plan.stops[index]['actions']
                    view = next((k for k, a in enumerate(actions) if args.stop_at_view and a['kind'] == 'wait'
                                 and a['task'] == args.stop_at_view), None)
                    if view is not None:
                        done = view == 0 or cruise_tasks.execute_stop(
                            driver, plan.stops[index], entry['actions'], recognizer=recognizer, last=view)
                        if done:
                            display(u'    >>> 已到 %s 观察位置并对准，停车退出（镜头现在就是巡航拍照的视角）' % args.stop_at_view)
                            last_leg = index + 1
                            index += 1
                            break
                    done = cruise_tasks.execute_stop(driver, plan.stops[index], entry['actions'],
                                                     recognizer=recognizer)
                if not done:
                    entry['ok'], ok = False, False
                    entry['reason'] = '观察动作未完成'
                    break
                if entry['actions']:
                    departure = entry['actions'][-1]
                    if (departure.get('purpose') == '复位到行驶方向' and
                            'accepted_turn_error_deg' in departure):
                        departure_yaw_tolerance = cruise_tasks.OBSERVATION_TURN_LIMIT
            elif index < last_leg - 1 and args.pause > 0:
                time.sleep(args.pause)
            index += 1
    except KeyboardInterrupt:
        ok = False
        run['interrupted'] = True
        if run['legs']:
            run['legs'][-1].update(ok=False, reason='用户中断')
        raise
    except Exception as exc:
        ok = False
        if run['legs']:
            run['legs'][-1].update(ok=False, reason=str(exc))
        raise
    finally:
        driver.stop()
        run['total_s'] = round(time.time() - t_start, 2)
        run['relocalize_calls'] = getattr(driver, 'relocalize_calls', 0)
        run['learned'] = {'extra_linear': params.extra_linear, 'extra_rotate': params.extra_rotate}
        run['ok'] = ok
        completed = '全程完成' if args.from_leg == 1 and last_leg == len(legs) else '所选路段完成'
        if plan:
            waits = sum(action.get('kind') == 'wait' and action.get('ok', False)
                        for leg in run['legs'] for action in leg.get('actions', []))
            print('%s，总用时 %.1fs（完成识别占位 %d 次×1秒）' % (
                completed if ok else '中途停止', run['total_s'], waits))
        else:
            print('%s，总用时 %.1fs（含停车点停留 %.1fs×%d）' % (
                completed if ok else '中途停止', run['total_s'], args.pause, max(0, len(run['legs']) - 1)))
        save_run(run)
        if recognizer is not None:
            if ok:
                recognizer.finish()
            else:
                recognizer.abort()
                display(u'巡航未完成，已拍照片与已完成识别在 %s' % recognizer.store.directory)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\n已中断，请确认车辆实际停稳')
    except RuntimeError as exc:
        sys.exit('错误：%s' % exc)
