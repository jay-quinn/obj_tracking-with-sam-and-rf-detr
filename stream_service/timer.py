#!/usr/bin/env python3
"""
计时器模块
"""

import time


class ObjectTimer:
    """
    对象计时器类
    用于追踪对象在不同状态下的持续时间
    """

    def __init__(self):
        """
        初始化计时器
        """
        self.timers = {}  # {obj_id: {'state': str, 'start_time': float, 'total_time': float}}
        self.state_durations = {}  # {obj_id: {state: duration}}

    def start_timer(self, obj_id, state):
        """
        启动对象的计时器

        Args:
            obj_id: 对象ID
            state: 对象当前状态
        """
        current_time = time.time()

        if obj_id not in self.timers:
            self.timers[obj_id] = {
                'state': state,
                'start_time': current_time,
                'total_time': 0.0
            }
            self.state_durations[obj_id] = {}

    def update_timer(self, obj_id, new_state):
        """
        更新对象的计时器

        Args:
            obj_id: 对象ID
            new_state: 对象新状态

        Returns:
            dict: 更新后的计时器信息
        """
        current_time = time.time()

        if obj_id not in self.timers:
            self.start_timer(obj_id, new_state)
            return self.get_timer_info(obj_id)

        timer = self.timers[obj_id]
        old_state = timer['state']

        # 如果状态改变，累计旧状态的时间
        if old_state != new_state:
            elapsed = current_time - timer['start_time']
            timer['total_time'] += elapsed

            # 更新状态持续时间
            if obj_id not in self.state_durations:
                self.state_durations[obj_id] = {}

            if old_state not in self.state_durations[obj_id]:
                self.state_durations[obj_id][old_state] = 0.0

            self.state_durations[obj_id][old_state] += elapsed

            # 更新为新状态
            timer['state'] = new_state
            timer['start_time'] = current_time

        return self.get_timer_info(obj_id)

    def get_timer_info(self, obj_id):
        """
        获取对象的计时器信息

        Args:
            obj_id: 对象ID

        Returns:
            dict: 计时器信息
        """
        if obj_id not in self.timers:
            return None

        timer = self.timers[obj_id]
        current_time = time.time()
        current_state_duration = current_time - timer['start_time']

        return {
            'obj_id': obj_id,
            'current_state': timer['state'],
            'current_state_duration': current_state_duration,
            'total_time': timer['total_time'] + current_state_duration,
            'state_durations': self.state_durations.get(obj_id, {})
        }

    def reset(self, obj_id=None):
        """
        重置计时器

        Args:
            obj_id: 要重置的对象ID，如果为None则重置所有
        """
        if obj_id is None:
            self.timers.clear()
            self.state_durations.clear()
        else:
            if obj_id in self.timers:
                del self.timers[obj_id]
            if obj_id in self.state_durations:
                del self.state_durations[obj_id]


def main():
    print("计时器模块")
    timer = ObjectTimer()
    print("对象计时器已初始化")

    # 示例用法
    timer.start_timer(1, 'still')
    time.sleep(0.1)
    info = timer.update_timer(1, 'moveright')
    print(f"对象1计时信息: {info}")


if __name__ == "__main__":
    main()
