import numpy as np
from read_sofa import load_sofa, get_hrir

data = load_sofa("D2_44K_16bit_256tap_FIR_SOFA.sofa")

az = data["source_position"][0]
el = data["source_position"][1]

target_el = 0.0  # הגובה שאתה רוצה (מעלות)

# כל האינדקסים עם אותו elevation
idx = np.where(np.isclose(el, target_el))[0]
# המיקומים וה-HRIRs של אותה טבעת
az_ring = az[idx]                    # shape (400,)
positions = data["source_position"][:, idx]   # (3, 400)
hrir_left = get_hrir(data, position_index = idx, ear=0)  # 256 samples
hrir_right = get_hrir(data, position_index = idx, ear=1)


print(idx)