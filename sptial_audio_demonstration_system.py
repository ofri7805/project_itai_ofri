import numpy as np
from read_sofa import load_sofa, get_hrir
from import_export_audio import  find_input_song ,load_as_mono
from export_audio import process_song
def create_two_chanales (mono_samples,az_ring,target_az):
    angle_idx = np.argmin(np.abs(az_ring - target_az))
    y_L = np.convolve(mono_samples, hrir_left[:,angle_idx], mode='full')
    y_R = np.convolve(mono_samples, hrir_right[:,angle_idx], mode='full')
    return y_L , y_R
data = load_sofa("D2_44K_16bit_256tap_FIR_SOFA.sofa")

az = data["source_position"][0]
el = data["source_position"][1]

print(data["source_position"][:,1585])
target_el = 0.0  # הגובה שאתה רוצה (מעלות)

# כל האינדקסים עם אותו elevation
idx = np.where(np.isclose(el, target_el))[0]
# המיקומים וה-HRIRs של אותה טבעת
az_ring = az[idx]                    # shape (400,)
print(az_ring.shape)
positions = data["source_position"][:, idx]   # (3, 400)
hrir_left = get_hrir(data, position_index = idx, ear=0)  # 256 samples
hrir_right = get_hrir(data, position_index = idx, ear=1)
print(hrir_left.shape)
input_path = find_input_song()
mono_samples, sample_rate_hz = load_as_mono(input_path)

# target_az = 180.0  # למשל 90 מעלות (כדי לדמות סאונד שמגיע מצד שמאל)
# # 2. מציאת האינדקס של הזווית הכי קרובה ל-target_az מתוך הטבעת שלנו (az_ring)
# angle_idx = np.argmin(np.abs(az_ring - target_az))
# y_L = np.convolve(mono_samples, hrir_left[angle_idx, :], mode='full')
# y_R = np.convolve(mono_samples, hrir_right[angle_idx,:], mode='full')


azimuth_full_right = 90
azimuth_full_left = 270

left_channel180 , right_channel180 = create_two_chanales(mono_samples,az_ring,azimuth_full_left)
left_channel0 , right_channel0 = create_two_chanales(mono_samples,az_ring,azimuth_full_right)



out_right = process_song(left_channel0, right_channel0, sample_rate_hz, azimuth_full_right, input_path)
out_left = process_song(left_channel180, right_channel180, sample_rate_hz, azimuth_full_left , input_path)




print(sample_rate_hz)

print(idx)