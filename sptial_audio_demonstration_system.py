import numpy as np
from scipy.spatial import ConvexHull
import matplotlib.pyplot as plt
from read_sofa import load_sofa, get_hrir
from import_export_audio import  find_input_song ,load_as_mono
from export_audio import process_song
def circular_trajectory(t, speed_hz=0.2):
    """
    מקור השמע מסתובב סביב המאזין במעגל אופקי מושלם.
    speed_hz: כמה סיבובים מלאים המקור עושה בשנייה (0.2 = סיבוב כל 5 שניות).
    """
    # חישוב הזווית: מתחיל מ-0, עולה בהדרגה, ומתאפס כל 360 מעלות
    az = (t * speed_hz * 360) % 360.0
    
    # הגובה נשאר קבוע על קו האוזניים (0 מעלות)
    el = 180 
    return az, el

def vertical_bounce_trajectory(t, speed_hz=0.2, fixed_az=0.0):
    """
    מקור השמע עולה מלמטה למעלה, ואז יורד חזרה בצורה חלקה (גל סינוס).
    speed_hz: תדירות המחזור השלם של עלייה וירידה.
    """
    # משתמשים בסינוס שמוזז בפאזה (פאי חלקי 2) כדי להתחיל בדיוק ב-90- (למטה) ב-t=0
    el = 90.0 * np.sin(2 * np.pi * speed_hz * t - (np.pi / 2))
    
    az = fixed_az
    return az, el
def spiral_trajectory(t, az_speed_hz=0.2, el_speed_hz=0.5):
    """
    מקור השמע מסתובב סביב המאזין במעגל אופקי, ובמקביל עולה ויורד בצורת גל.
    az_speed_hz: מהירות הסיבוב האופקי (כמה סיבובים מלאים בשנייה).
    el_speed_hz: מהירות העלייה והירידה האנכית (כמה מחזורי עלייה-ירידה בשנייה).
    """
    # סיבוב סביב המשתמש: מתחיל מ-0, עולה, ומתאפס ב-360
    az = (t * az_speed_hz * 360) % 360.0
    
    # עלייה וירידה: תנועת סינוס בין 90 למינוס 90
    el = 90.0 * np.sin(2 * np.pi * el_speed_hz * t - (np.pi / 2))
    
    return az, el

def create_two_channels(mono_samples, sample_rate, inverse_matrices, triangles, hrir_left, hrir_right,trajectory_func, L=512):
   # 1. Convert target angles to a cartesian vector
    
    
    
    M = len(hrir_left[:, 0])  # Filter length (e.g., 256 taps)
    N = 1024      # FFT size (Next power of 2 greater than L + M - 1)
    

    
    # Initialize separate OLA tail buffers for left and right channels
    tail_L = np.zeros(M - 1)
    tail_R = np.zeros(M - 1)
    
    # Arrays to store output audio frames
    output_chunks_L = []
    output_chunks_R = []
    
    # Real-time segmentation loop (processing block by block)
    for block_idx, i in enumerate(range(0, len(mono_samples), L)):
        current_time_sec = block_idx * (L / sample_rate)
        
        # קריאה לפונקציית המסלול שהעברנו מבחוץ
        current_az, current_el = trajectory_func(current_time_sec)
        
        # המרת הזוויות לוקטור וחישוב אינטרפולציה
        az_rad = np.radians(current_az)
        el_rad = np.radians(current_el)
        p_vector = np.array([
        np.cos(el_rad) * np.cos(az_rad),
        np.cos(el_rad) * np.sin(az_rad),
        np.sin(el_rad)
        ])
    
        # 2. Find the containing triangle and corresponding barycentric weights using your existing function
        winning_index, weights = find_triangle_and_weights(p_vector, inverse_matrices)
        tri_indices = triangles[winning_index]
    
        # 3. Linearly interpolate the HRIR filters based on the weights
        h_L = (weights[0] * hrir_left[:, tri_indices[0]]  +
               weights[1] * hrir_left[:, tri_indices[1]] +
               weights[2] * hrir_left[:, tri_indices[2]])
           
        h_R = (weights[0] * hrir_right[:, tri_indices[0]] +
               weights[1] * hrir_right[:, tri_indices[1]] +
               weights[2] * hrir_right[:, tri_indices[2]])
        
        block = mono_samples[i:i + L]
        
        # Handle the very last block if it is shorter than block size L
        if len(block) < L:
            block = np.pad(block, (0, L - len(block)))
        # Pre-compute FFT for both filters once before entering the loop
        H_L = np.fft.rfft(h_L, n=N)
        H_R = np.fft.rfft(h_R, n=N)
        # Fast Convolution: execution of standard FFT on the padded input block
        X = np.fft.rfft(block, n=N)
        y_L = np.fft.irfft(X * H_L).real
        y_R = np.fft.irfft(X * H_R).real
        
        # Overlap-Add (OLA) execution for the Left channel
        y_L[0:M - 1] += tail_L
        tail_L = y_L[L:L + M - 1]
        
        # Overlap-Add (OLA) execution for the Right channel
        y_R[0:M - 1] += tail_R
        tail_R = y_R[L:L + M - 1]
        
        # Save only the valid time frame (length L) for the final output
        output_chunks_L.append(y_L[0:L])
        output_chunks_R.append(y_R[0:L])
        
    # Concatenate all blocks to reconstruct the continuous stereo stream
    final_L = np.concatenate(output_chunks_L)
    final_R = np.concatenate(output_chunks_R)
    
    return final_L, final_R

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
    return inverse_matrices, triangles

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
inverse_matrices, triangles = create_triangels_grid(az, el)

print(data["source_position"][:,1585])
# במקום לטעון רק טבעת, אנחנו טוענים את ה-HRIR של כל הנקודות הקיימות (למשל כל ה-1585)
# בצורה הזו האינדקסים של המשולשים יתאימו בול לאינדקסים של הפילטרים
all_indices = np.arange(len(az))

hrir_left = get_hrir(data, position_index=all_indices, ear=0)  
hrir_right = get_hrir(data, position_index=all_indices, ear=1)

print("Full HRIR left shape:", hrir_left.shape)  # אמור להציג (256, 1585) ולא (256, 400)
N = 1 # number of song in input dir 
input_path = find_input_song(N)
mono_samples, sample_rate_hz = load_as_mono(input_path)

# target_az = 180.0  # למשל 90 מעלות (כדי לדמות סאונד שמגיע מצד שמאל)
# # 2. מציאת האינדקס של הזווית הכי קרובה ל-target_az מתוך הטבעת שלנו (az_ring)
# angle_idx = np.argmin(np.abs(az_ring - target_az))
# y_L = np.convolve(mono_samples, hrir_left[angle_idx, :], mode='full')
# y_R = np.convolve(mono_samples, hrir_right[angle_idx,:], mode='full')


left_channel , right_channel = create_two_channels(
    mono_samples,sample_rate_hz,inverse_matrices, triangles, hrir_left, hrir_right,
 trajectory_func = spiral_trajectory
 )

out = process_song(left_channel, right_channel, sample_rate_hz, "spiral_trajectory", input_path)


# left_channel180 , right_channel180 = create_two_chanales(mono_samples,az_ring,azimuth_full_left)
# left_channel0 , right_channel0 = create_two_chanales(mono_samples,az_ring,azimuth_full_right)



# out_right = process_song(left_channel0, right_channel0, sample_rate_hz, azimuth_full_right, input_path)
# out_left = process_song(left_channel180, right_channel180, sample_rate_hz, azimuth_full_left , input_path)




print(sample_rate_hz)
