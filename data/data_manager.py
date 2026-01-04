# -*- coding: utf-8 -*-
# data/data_manager.py

from pathlib import Path
import sys

# 尝试导入配置，如果直接运行此脚本则添加父目录路径
try:
    from config.device_setup import MEAS_FILES
    from data.meas_loader import load_measurement_data
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from config.device_setup import MEAS_FILES



class DataManager:
    def __init__(self):
        self.datasets = {}
        # 自动定位到当前文件所在目录下的 files 文件夹
        self.base_path = Path(__file__).resolve().parent / "files"

    def load_all_data(self):
        """加载所有尺寸的测量数据到内存"""
        print(f">>> [DataManager] 正在从 {self.base_path} 加载数据...")

        if not self.base_path.exists():
            print(f"❌ 错误: 数据目录不存在: {self.base_path}")
            return

        for geo_key, filename in MEAS_FILES.items():
            file_path = self.base_path / filename

            if file_path.exists():
                try:
                    df = load_measurement_data(str(file_path))
                    # 统一大写
                    df.columns = [c.strip().upper() for c in df.columns]
                    self.datasets[geo_key] = df
                    print(f"    ✅ [{geo_key}] 加载成功: {filename} ({len(df)} 行)")
                except Exception as e:
                    print(f"    ❌ [{geo_key}] 解析失败: {e}")
                    self.datasets[geo_key] = None
            else:
                print(f"    ⚠️ 警告: 文件缺失 [{geo_key}]: {filename}")
                self.datasets[geo_key] = None

    def get_data(self, geo_key):
        return self.datasets.get(geo_key)

    # ==========================================
    # [新增] 导出 CSV 供人工检查
    # ==========================================
    def export_debug_data(self, output_folder="debug_check"):
        """
        将所有加载的数据导出为 .csv 文件，方便用户检查。
        """
        # 在当前目录下创建输出文件夹
        out_dir = Path(__file__).resolve().parent / output_folder
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n>>> [Debug] 正在导出数据到文件夹: {out_dir}")

        count = 0
        for key, df in self.datasets.items():
            if df is not None and not df.empty:
                # 文件名: debug_long.csv, debug_cv_macro.csv 等
                save_name = f"check_{key}.csv"
                save_path = out_dir / save_name

                df.to_csv(save_path, index=False)
                print(f"    💾 已保存: {save_name}")
                count += 1
            else:
                print(f"    ⚠️ 跳过: {key} (数据为空)")

        print(f">>> 导出完成！共 {count} 个文件。请去文件夹查看。")


# ==========================================
# 测试入口
# ==========================================
if __name__ == "__main__":
    print(">>> 🧪 开始运行 DataManager 测试...")

    dm = DataManager()

    # 1. 加载数据
    dm.load_all_data()

    # 2. 导出检查 (这是你要求的步骤)
    dm.export_debug_data()

    print("\n✅ 测试结束。")