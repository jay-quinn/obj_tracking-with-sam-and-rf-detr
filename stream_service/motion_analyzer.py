#!/usr/bin/env python3
"""
移动状态计算模块
"""

import numpy as np


class MotionAnalyzer:
    """
    移动状态分析类
    分析目标的移动方向和状态
    """

    def __init__(self, movement_threshold=5.0):
        """
        初始化移动状态分析器

        Args:
            movement_threshold (float): 移动阈值（像素），小于此值视为静止
        """
        self.movement_threshold = movement_threshold
        self.prev_positions = {}

    def analyze_motion(self, obj_id, current_bbox):
        """
        分析单个目标的移动状态

        Args:
            obj_id: 目标ID
            current_bbox: 当前边界框 [x1, y1, x2, y2]

        Returns:
            str: 移动状态 ('moveleft', 'moveright', 'moveup', 'movedown', 'still', 'notshown')
        """
        # 计算中心点
        cx = (current_bbox[0] + current_bbox[2]) / 2
        cy = (current_bbox[1] + current_bbox[3]) / 2
        current_center = np.array([cx, cy])

        # 如果是第一次出现
        if obj_id not in self.prev_positions:
            self.prev_positions[obj_id] = current_center
            return 'still'

        # 计算位移
        prev_center = self.prev_positions[obj_id]
        displacement = current_center - prev_center

        # 更新位置
        self.prev_positions[obj_id] = current_center

        # 判断移动状态
        dx, dy = displacement
        distance = np.linalg.norm(displacement)

        if distance < self.movement_threshold:
            return 'still'

        # 判断主要移动方向
        if abs(dx) > abs(dy):
            return 'moveright' if dx > 0 else 'moveleft'
        else:
            return 'movedown' if dy > 0 else 'moveup'

    def reset(self, obj_id=None):
        """
        重置追踪状态

        Args:
            obj_id: 要重置的对象ID，如果为None则重置所有
        """
        if obj_id is None:
            self.prev_positions.clear()
        elif obj_id in self.prev_positions:
            del self.prev_positions[obj_id]


def main():
    print("移动状态计算模块")
    analyzer = MotionAnalyzer(movement_threshold=5.0)
    print("移动状态分析器已初始化")
    print(f"移动阈值: {analyzer.movement_threshold} 像素")


if __name__ == "__main__":
    main()
