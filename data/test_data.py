# test_data.py
from data.data_manager import DataManager

dm = DataManager()
dm.load_all_data()

# 测试能不能取到 'long' 的数据
df_long = dm.get_data('long')
if df_long is not None:
    print("\n检查 'long' 数据列名:", df_long.columns.tolist())
    # 看看有没有 ID 和 VGS
    if 'ID' in df_long.columns and 'VGS' in df_long.columns:
        print(">>> 数据层验证通过！可以进行下一步 SpiceDriver 开发。")
    else:
        print(">>> 警告：列名不匹配，请检查 .mea 文件头或 meas_loader 解析逻辑。")