from ultralytics import YOLO
import os

def main():
    # 1. 配置路径
    # data_yaml_path = "/home/nosudo/huqk/CATL/track/dataset_split_new/data.yaml"
    # output_dir = "/home/nosudo/huqk/CATL/track/yolo11_arm_train"
    data_yaml_path = "/home/nosudo/huqk/CATL/track/mars_split/data.yaml"
    output_dir = "/home/nosudo/huqk/CATL/track/yolo11_mars"

    # 2. 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 3. 加载YOLO11模型
    model = YOLO("yolo11n.pt")
    
    # 4. 开始训练 - 明确指定project参数来控制保存路径
    results = model.train(
        data=data_yaml_path,
        epochs=50,
        batch=8,
        imgsz=640,
        device=0,
        project=output_dir,        # 指定项目目录
        name="detect_model_1204_16",   # 子目录名称
        pretrained=True,
        lr0=0.001,
        save=True,
        patience=10
    )
    
    # 5. 验证模型保存 - 使用正确的路径组合
    best_model_path = os.path.join(output_dir, "detect_model_1204_16", "weights", "best.pt")
    if os.path.exists(best_model_path):
        print(f"训练完成！最佳模型已保存到：{best_model_path}")
    else:
        print("警告：仍未找到保存的最佳模型文件")
        # 再次检查默认保存路径
        default_path = os.path.join("runs", "detect", "detect_model_1204_16", "weights", "best.pt")
        if os.path.exists(default_path):
            print(f"模型保存在默认路径：{default_path}")
            # 可以选择将文件复制到期望位置
            import shutil
            target_dir = os.path.join(output_dir, "detect_model_1204_16", "weights")
            os.makedirs(target_dir, exist_ok=True)
            shutil.copy(default_path, best_model_path)
            print(f"已将模型复制到：{best_model_path}")

if __name__ == "__main__":
    main()