# -*- coding: utf-8 -*-#完成
# data/data_manager.py

from pathlib import Path
import sys
import re

# ✅ 这段必须这样写：确保无论如何都能导入两个函数
try:
    from config.device_setup import MEAS_FILES
    from data.meas_loader import load_measurement_data, load_iv_split_by_page
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from config.device_setup import MEAS_FILES
    from data.meas_loader import load_measurement_data, load_iv_split_by_page


class DataManager:
    def __init__(self):
        self.datasets = {}
        self.base_path = Path(__file__).resolve().parent / "files"
        self.iv12 = {}

    def load_all_data(self):
        print(f">>> [DataManager] 正在从 {self.base_path} 加载数据...")

        if not self.base_path.exists():
            print(f"❌ 错误: 数据目录不存在: {self.base_path}")
            return

        for geo_key, filename in MEAS_FILES.items():
            file_path = self.base_path / filename
            if file_path.exists():
                try:
                    df = load_measurement_data(str(file_path))
                    df.columns = [c.strip().upper() for c in df.columns]
                    self.datasets[geo_key] = df
                    print(f"    ✅ [{geo_key}] 加载成功: {filename} ({len(df)} 行)")
                except Exception as e:
                    print(f"    ❌ [{geo_key}] 解析失败: {filename} -> {repr(e)}")
                    self.datasets[geo_key] = None
            else:
                print(f"    ⚠️ 警告: 文件缺失 [{geo_key}]: {filename}")
                self.datasets[geo_key] = None

    def get_data(self, geo_key):
        return self.datasets.get(geo_key)

    def export_debug_data(self, output_folder="debug_check"):
        out_dir = Path(__file__).resolve().parent / output_folder
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n>>> [Debug] 正在导出数据到文件夹: {out_dir}")

        count = 0
        for key, df in self.datasets.items():
            if df is not None and not df.empty:
                save_name = f"check_{key}.csv"
                df.to_csv(out_dir / save_name, index=False)
                print(f"    💾 已保存: {save_name}")
                count += 1
            else:
                print(f"    ⚠️ 跳过: {key} (数据为空)")

        print(f">>> 导出完成！共 {count} 个文件。")

    def build_iv_splits_12(self, suffix_map=None, export_csv=True, output_folder="debug_iv_split"):
        """
        生成 12 份 IV 拆分数据（3*4），不合并：
          idvg_low_<suffix>, idvg_high_<suffix>, idvd_<suffix>

        返回 self.iv12，并且 setattr(self, name, df)
        """
        if suffix_map is None:
            suffix_map = {}

        self.iv12 = {}
        print(f"\n>>> [DataManager] 生成 12 份 IV 拆分数据（不合并） base_path={self.base_path}")

        fail_cnt = 0
        for geo_key, filename in MEAS_FILES.items():
            file_path = self.base_path / filename
            if not file_path.exists():
                print(f"    ⚠️ 文件不存在: {filename}")
                continue

            try:
                low_df, high_df, vd_df = load_iv_split_by_page(str(file_path))
            except Exception as e:
                fail_cnt += 1
                # 打印前 8 个失败原因，避免刷屏
                if fail_cnt <= 8:
                    print(f"    ❌ [{geo_key}] 拆分失败: {filename} -> {repr(e)}")
                continue

            suffix = suffix_map.get(geo_key, geo_key)
            safe_suffix = re.sub(r'[^0-9a-zA-Z_]+', '_', str(suffix))

            name_low = f"idvg_low_{safe_suffix}"
            name_high = f"idvg_high_{safe_suffix}"
            name_vd = f"idvd_{safe_suffix}"

            self.iv12[name_low] = low_df
            self.iv12[name_high] = high_df
            self.iv12[name_vd] = vd_df

            setattr(self, name_low, low_df)
            setattr(self, name_high, high_df)
            setattr(self, name_vd, vd_df)

            print(f"    ✅ [{geo_key}] -> {name_low}({len(low_df)}), {name_high}({len(high_df)}), {name_vd}({len(vd_df)})")

        print(f">>> [DataManager] 完成：共 {len(self.iv12)} 份（理论应为 12）")

        if export_csv:
            self.export_iv12_debug_csv(output_folder=output_folder)

        return self.iv12

    def export_iv12_debug_csv(self, output_folder="debug_iv_split"):
        if not isinstance(self.iv12, dict) or len(self.iv12) == 0:
            print("⚠️ [Debug] iv12 为空：请先运行 build_iv_splits_12()")
            return

        out_dir = Path(__file__).resolve().parent / output_folder
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n>>> [Debug] 导出 IV 拆分数据到: {out_dir}")

        count = 0
        for name, df in self.iv12.items():
            if df is None or df.empty:
                print(f"    ⚠️ 跳过: {name} (空)")
                continue

            save_path = out_dir / f"{name}.csv"
            df.to_csv(save_path, index=False)
            print(f"    💾 已保存: {save_path.name}")
            count += 1

        print(f">>> [Debug] 导出完成：{count} 个 csv")


if __name__ == "__main__":
    print(">>> 🧪 开始运行 DataManager 测试...")

    dm = DataManager()

    dm.load_all_data()
    dm.export_debug_data()

    iv12 = dm.build_iv_splits_12(export_csv=True)

    print("\n>>> 可用的 iv12 keys（前 20 个）:")
    keys = list(iv12.keys())
    print(keys[:20])

    # 不要写死 long/short，随便展示一个存在的 key
    if keys:
        k0 = keys[0]
        print(f"\n>>> 示例：{k0}")
        print(iv12[k0].head())

    print("\n✅ 测试结束。")
