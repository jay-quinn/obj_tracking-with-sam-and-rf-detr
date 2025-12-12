#!/usr/bin/env python3
"""
将 RF-DETR 的 log.txt (JSON格式) 转换为 TensorBoard 格式
"""

import json
import argparse
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter


def parse_log_file(log_path):
    """
    解析 log.txt 文件,每行是一个 JSON 对象
    """
    logs = []
    with open(log_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    log_entry = json.loads(line)
                    logs.append(log_entry)
                except json.JSONDecodeError as e:
                    print(f"警告: 跳过无效的 JSON 行: {line[:50]}... 错误: {e}")
    return logs


def write_to_tensorboard(logs, output_dir):
    """
    将解析的日志写入 TensorBoard

    Args:
        logs: 日志条目列表
        output_dir: TensorBoard 输出目录
    """
    writer = SummaryWriter(output_dir)

    print(f"开始写入 TensorBoard 日志到: {output_dir}")
    print(f"总共 {len(logs)} 个 epoch")

    for log in logs:
        epoch = log.get('epoch', 0)

        # === 训练指标 ===
        if 'train_loss' in log:
            writer.add_scalar('Train/total_loss', log['train_loss'], epoch)
        if 'train_loss_ce' in log:
            writer.add_scalar('Train/loss_ce', log['train_loss_ce'], epoch)
        if 'train_loss_bbox' in log:
            writer.add_scalar('Train/loss_bbox', log['train_loss_bbox'], epoch)
        if 'train_loss_giou' in log:
            writer.add_scalar('Train/loss_giou', log['train_loss_giou'], epoch)
        if 'train_class_error' in log:
            writer.add_scalar('Train/class_error', log['train_class_error'], epoch)
        if 'train_lr' in log:
            writer.add_scalar('Train/learning_rate', log['train_lr'], epoch)

        # === 验证指标 (regular model) ===
        if 'test_loss' in log:
            writer.add_scalar('Val/total_loss', log['test_loss'], epoch)
        if 'test_loss_ce' in log:
            writer.add_scalar('Val/loss_ce', log['test_loss_ce'], epoch)
        if 'test_loss_bbox' in log:
            writer.add_scalar('Val/loss_bbox', log['test_loss_bbox'], epoch)
        if 'test_loss_giou' in log:
            writer.add_scalar('Val/loss_giou', log['test_loss_giou'], epoch)
        if 'test_class_error' in log:
            writer.add_scalar('Val/class_error', log['test_class_error'], epoch)

        # === mAP 指标 (regular model) ===
        if 'test_results_json' in log:
            results = log['test_results_json']
            if 'map' in results:
                writer.add_scalar('Val/mAP@50', results['map'], epoch)

            # 每个类别的 mAP@50
            if 'class_map' in results:
                for class_info in results['class_map']:
                    class_name = class_info.get('class', 'unknown')
                    if class_name != 'all':
                        if 'map@50' in class_info:
                            writer.add_scalar(f'Val/mAP@50/{class_name}',
                                            class_info['map@50'], epoch)
                        if 'map@50:95' in class_info:
                            writer.add_scalar(f'Val/mAP@50-95/{class_name}',
                                            class_info['map@50:95'], epoch)
                        if 'precision' in class_info:
                            writer.add_scalar(f'Val/Precision/{class_name}',
                                            class_info['precision'], epoch)
                        if 'recall' in class_info:
                            writer.add_scalar(f'Val/Recall/{class_name}',
                                            class_info['recall'], epoch)

                # 所有类别的平均值
                for class_info in results['class_map']:
                    if class_info.get('class') == 'all':
                        if 'map@50:95' in class_info:
                            writer.add_scalar('Val/mAP@50-95',
                                            class_info['map@50:95'], epoch)
                        if 'precision' in class_info:
                            writer.add_scalar('Val/Precision',
                                            class_info['precision'], epoch)
                        if 'recall' in class_info:
                            writer.add_scalar('Val/Recall',
                                            class_info['recall'], epoch)

        # === EMA 模型指标 ===
        if 'ema_test_loss' in log:
            writer.add_scalar('Val_EMA/total_loss', log['ema_test_loss'], epoch)
        if 'ema_test_loss_ce' in log:
            writer.add_scalar('Val_EMA/loss_ce', log['ema_test_loss_ce'], epoch)
        if 'ema_test_loss_bbox' in log:
            writer.add_scalar('Val_EMA/loss_bbox', log['ema_test_loss_bbox'], epoch)
        if 'ema_test_loss_giou' in log:
            writer.add_scalar('Val_EMA/loss_giou', log['ema_test_loss_giou'], epoch)

        # === EMA mAP 指标 ===
        if 'ema_test_results_json' in log:
            results = log['ema_test_results_json']
            if 'map' in results:
                writer.add_scalar('Val_EMA/mAP@50', results['map'], epoch)

            # EMA 每个类别的 mAP
            if 'class_map' in results:
                for class_info in results['class_map']:
                    if class_info.get('class') == 'all':
                        if 'map@50:95' in class_info:
                            writer.add_scalar('Val_EMA/mAP@50-95',
                                            class_info['map@50:95'], epoch)
                        if 'precision' in class_info:
                            writer.add_scalar('Val_EMA/Precision',
                                            class_info['precision'], epoch)
                        if 'recall' in class_info:
                            writer.add_scalar('Val_EMA/Recall',
                                            class_info['recall'], epoch)

        # === Best 指标 ===
        if 'all_best_res' in log:
            writer.add_scalar('Best/mAP@50-95', log['all_best_res'], epoch)
        if 'regular_best_res' in log:
            writer.add_scalar('Best/regular_mAP@50-95', log['regular_best_res'], epoch)
        if 'ema_best_res' in log:
            writer.add_scalar('Best/ema_mAP@50-95', log['ema_best_res'], epoch)

    writer.close()
    print(f"\n✓ TensorBoard 日志写入完成!")
    print(f"  输出目录: {output_dir}")
    print(f"  处理了 {len(logs)} 个 epoch")
    print(f"\n使用以下命令查看:")
    print(f"  tensorboard --logdir {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='将 RF-DETR log.txt 转换为 TensorBoard 格式')
    parser.add_argument('--log-file', type=str,
                       default='/home/nosudo/qianyj/rfdetr_ningde/output_rfdetr_nano/log.txt',
                       help='log.txt 文件路径')
    parser.add_argument('--output-dir', type=str,
                       default='/home/nosudo/qianyj/rfdetr_ningde/output_rfdetr_nano/tensorboard',
                       help='TensorBoard 输出目录')

    args = parser.parse_args()

    log_path = Path(args.log_file)
    output_dir = Path(args.output_dir)

    # 检查输入文件
    if not log_path.exists():
        print(f"错误: log.txt 文件不存在: {log_path}")
        return

    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("RF-DETR log.txt -> TensorBoard 转换工具")
    print("=" * 70)
    print(f"输入文件: {log_path}")
    print(f"输出目录: {output_dir}")
    print("=" * 70)

    # 解析日志
    logs = parse_log_file(log_path)

    if not logs:
        print("错误: 没有找到有效的日志条目")
        return

    # 写入 TensorBoard
    write_to_tensorboard(logs, output_dir)

    print("\n" + "=" * 70)
    print("转换完成!")
    print("=" * 70)


if __name__ == '__main__':
    main()
