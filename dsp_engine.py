import numpy as np

class Spatializer:
    def __init__(self, hrir_left, hrir_right, inverse_matrices, triangles, block_size=512):
        self.hrir_left = hrir_left
        self.hrir_right = hrir_right
        self.inverse_matrices = inverse_matrices
        self.triangles = triangles
        
        self.L = block_size
        self.M = len(hrir_left[:, 0])
        self.N = 1024 # Next power of 2
        
        # State variables for Overlap-Add
        self.tail_L = np.zeros(self.M - 1)
        self.tail_R = np.zeros(self.M - 1)
        
    def _find_triangle_and_weights(self, p_vector):
        all_weights = np.einsum('nij,j->ni', self.inverse_matrices, p_vector)
        tolerance = -1e-5
        inside_triangle = np.all(all_weights >= tolerance, axis=1)
        winning_index = np.where(inside_triangle)[0][0]
        winning_weights = all_weights[winning_index]
        return winning_index, winning_weights / np.sum(winning_weights)

    def process_block(self, mono_block, az, el):
        # 1. Convert to cartesian
        az_rad = np.radians(az)
        el_rad = np.radians(el)
        p_vector = np.array([
            np.cos(el_rad) * np.cos(az_rad),
            np.cos(el_rad) * np.sin(az_rad),
            np.sin(el_rad)
        ])
        
        # 2. Interpolate HRIRs
        winning_index, weights = self._find_triangle_and_weights(p_vector)
        tri_indices = self.triangles[winning_index]
        
        h_L = (weights[0] * self.hrir_left[:, tri_indices[0]] +
               weights[1] * self.hrir_left[:, tri_indices[1]] +
               weights[2] * self.hrir_left[:, tri_indices[2]])
           
        h_R = (weights[0] * self.hrir_right[:, tri_indices[0]] +
               weights[1] * self.hrir_right[:, tri_indices[1]] +
               weights[2] * self.hrir_right[:, tri_indices[2]])
               
        # 3. Fast Convolution via FFT
        H_L = np.fft.rfft(h_L, n=self.N)
        H_R = np.fft.rfft(h_R, n=self.N)
        X = np.fft.rfft(mono_block, n=self.N)
        
        y_L = np.fft.irfft(X * H_L).real
        y_R = np.fft.irfft(X * H_R).real
        
        # 4. Overlap-Add
        y_L[0:self.M - 1] += self.tail_L
        self.tail_L = y_L[self.L:self.L + self.M - 1]
        
        y_R[0:self.M - 1] += self.tail_R
        self.tail_R = y_R[self.L:self.L + self.M - 1]
        
        return y_L[0:self.L], y_R[0:self.L]