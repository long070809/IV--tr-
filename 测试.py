from data.data_manager import DataManager
from spice.spice_driver import SpiceDriver
from config.device_setup import GLOBAL_ACTIVE_PARAMS

dm = DataManager()
dm.load_all_data()
dm.build_iv_splits_12(export_csv=False)

driver = SpiceDriver(dm)

stage = {
    "name": "Stage_Ultimate_36D_Global_Polish",
    "active_params": GLOBAL_ACTIVE_PARAMS,
    "target_curves": ["all"],
    "geo_keys": ["long", "short"],
    "loss_mode": "global_polish",
}

result = driver.run_stage({}, stage)
print(result["loss"])
print(result["breakdown"].keys())
print(result["align"])