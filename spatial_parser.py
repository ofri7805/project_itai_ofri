import numpy as np
from scipy.spatial import ConvexHull
from read_sofa import load_sofa, get_hrir

def create_triangles_grid(az, el): #בניית רשת המשולשים הכדורית
    az_rad = np.radians(az)
    el_rad = np.radians(el)
    x = np.cos(el_rad) * np.cos(az_rad)
    y = np.cos(el_rad) * np.sin(az_rad)
    z = np.sin(el_rad)
    points_3d = np.vstack((x, y, z)).T 

    hull = ConvexHull(points_3d)
    triangles = hull.simplices
    num_triangles = len(triangles)
    
    inverse_matrices = np.zeros((num_triangles, 3, 3))
    for i, tri_indices in enumerate(triangles):
        v1 = points_3d[tri_indices[0]]
        v2 = points_3d[tri_indices[1]]
        v3 = points_3d[tri_indices[2]]
        D = np.column_stack((v1, v2, v3))
        inverse_matrices[i] = np.linalg.inv(D)
        
    return inverse_matrices, triangles

def load_hrir_data(sofa_path="D2_44K_16bit_256tap_FIR_SOFA.sofa"):
    data = load_sofa(sofa_path)
    az = data["source_position"][0]
    el = data["source_position"][1]
    
    inverse_matrices, triangles = create_triangles_grid(az, el)
    all_indices = np.arange(len(az))
    hrir_left = get_hrir(data, position_index=all_indices, ear=0)  
    hrir_right = get_hrir(data, position_index=all_indices, ear=1)
    
    return hrir_left, hrir_right, inverse_matrices, triangles