import numpy as np
from scipy.spatial import ConvexHull
import matplotlib.pyplot as plt
from read_sofa import load_sofa, get_hrir
from import_export_audio import  find_input_song ,load_as_mono
from export_audio import process_song
def create_two_chanales (mono_samples,az_ring,target_az):
    angle_idx = np.argmin(np.abs(az_ring - target_az))
    y_L = np.convolve(mono_samples, hrir_left[:,angle_idx], mode='full')
    y_R = np.convolve(mono_samples, hrir_right[:,angle_idx], mode='full')
    return y_L , y_R

def create_triangels_grid(az,el):
    az_rad = np.radians(az)
    el_rad = np.radians(el)
    x = np.cos(el_rad) * np.cos(az_rad)
    y = np.cos(el_rad) * np.sin(az_rad)
    z = np.sin(el_rad)
    points_3d = np.vstack((x, y, z)).T 
# ==========================================
 #בניית רשת המשולשים הכדורית
# ==========================================
# הפונקציה מותחת את הרשת מסביב לכדור וסוגרת את הקטבים אוטומטית
    hull = ConvexHull(points_3d)
# המשתנה hull.simplices הוא מטריצה שבה כל שורה מכילה 3 אינדקסים.
# האינדקסים האלו מצביעים חזרה ל-points_3d ומגדירים כל קודקוד של המשולש.
    triangles = hull.simplices

    print(f"Total points: {len(points_3d)}")
    print(f"Total triangles generated: {len(triangles)}")
    num_triangles = len(triangles)

# נכין מערך שיחזיק את המטריצות ההופכיות של כל המשולשים
# מידות המערך: (מספר_משולשים, 3, 3)
    inverse_matrices = np.zeros((num_triangles, 3, 3))

    for i, tri_indices in enumerate(triangles):
    # שולפים את 3 הוקטורים של הקודקודים
        v1 = points_3d[tri_indices[0]]
        v2 = points_3d[tri_indices[1]]
        v3 = points_3d[tri_indices[2]]
    
    # בונים את המטריצה D (הוקטורים הם עמודות)
        D = np.column_stack((v1, v2, v3))
    
    # מחשבים ושומרים את המטריצה ההופכית
        inverse_matrices[i] = np.linalg.inv(D)
        return inverse_matrices

def find_triangle_and_weights(p_vector, inverse_matrices):
    # מכפילים את כל המטריצות ההופכיות בוקטור p במכה אחת
    # התוצאה היא מערך בגודל (מספר_משולשים, 3) המכיל את המשקלים
    all_weights = np.einsum('nij,j->ni', inverse_matrices, p_vector)
    
    # מחפשים את האינדקס של המשולש שבו כל 3 המשקלים חיוביים 
    # (משתמשים במספר קטן מאוד במקום אפס מוחלט כדי להתגבר על שגיאות עיגול)
    tolerance = -1e-5
    inside_triangle = np.all(all_weights >= tolerance, axis=1)
    
    # שולפים את האינדקס של המשולש המנצח
    winning_index = np.where(inside_triangle)[0][0]
    winning_weights = all_weights[winning_index]
    
    # מנרמלים את המשקלים כדי שהסכום שלהם יהיה בדיוק 1 (שומר על ווליום קבוע)
    normalized_weights = winning_weights / np.sum(winning_weights)
    
    return winning_index, normalized_weights




data = load_sofa("D2_44K_16bit_256tap_FIR_SOFA.sofa")

az = data["source_position"][0]
el = data["source_position"][1]
print(az)
print(el)
create_triangels_grid(az,el)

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

# left_channel180 , right_channel180 = create_two_chanales(mono_samples,az_ring,azimuth_full_left)
# left_channel0 , right_channel0 = create_two_chanales(mono_samples,az_ring,azimuth_full_right)



# out_right = process_song(left_channel0, right_channel0, sample_rate_hz, azimuth_full_right, input_path)
# out_left = process_song(left_channel180, right_channel180, sample_rate_hz, azimuth_full_left , input_path)




print(sample_rate_hz)

print(idx)