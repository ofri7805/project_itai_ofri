import numpy as np


def direction_vector(az, el):
    az_rad = np.radians(az)
    el_rad = np.radians(el)
    return np.array([
        np.cos(el_rad) * np.cos(az_rad),
        np.cos(el_rad) * np.sin(az_rad),
        np.sin(el_rad)
    ])


def vector_to_angles(p_vector):
    x, y, z = p_vector / np.linalg.norm(p_vector)
    az = np.degrees(np.arctan2(y, x)) % 360.0
    el = np.degrees(np.arcsin(np.clip(z, -1.0, 1.0)))
    return az, el


class Spatializer:
    def __init__(self, hrir_left, hrir_right, inverse_matrices, triangles, block_size=512):
        self.hrir_left = hrir_left
        self.hrir_right = hrir_right
        self.inverse_matrices = inverse_matrices
        self.triangles = triangles

        self.L = block_size
        self.M = len(hrir_left[:, 0])
        self.N = int(2 ** np.ceil(np.log2(self.L + self.M - 1)))  # Next power of 2

        # Rendering options (can be changed between blocks)
        self.interpolate = True   # False -> use the nearest measured HRIR only
        self.crossfade = True     # False -> switch filters abruptly (audible clicks)

        # State for Overlap-Save: last N input samples and the filter used on the previous block
        self.input_buffer = np.zeros(self.N)
        self.prev_H_L = None
        self.prev_H_R = None
        self.prev_key = None

        # Raised-cosine fade from the old filter to the new one over one block
        self.fade_in = 0.5 - 0.5 * np.cos(np.pi * (np.arange(self.L) + 0.5) / self.L)
        self.fade_out = 1.0 - self.fade_in

        # Last direction info, for display
        self.last_triangle = None
        self.last_weights = None

    def reset(self):
        self.input_buffer[:] = 0.0
        self.prev_H_L = None
        self.prev_H_R = None
        self.prev_key = None

    def _find_triangle_and_weights(self, p_vector):
        all_weights = np.einsum('nij,j->ni', self.inverse_matrices, p_vector)
        tolerance = -1e-5
        inside_triangle = np.all(all_weights >= tolerance, axis=1)
        candidates = np.where(inside_triangle)[0]
        if len(candidates) > 0:
            winning_index = candidates[0]
        else:
            # Numerical edge case: take the triangle whose smallest weight is the largest
            winning_index = np.argmax(all_weights.min(axis=1))
        winning_weights = np.clip(all_weights[winning_index], 0.0, None)
        return winning_index, winning_weights / np.sum(winning_weights)

    def locate(self, az, el):
        """Return (vertex indices, weights) used to render the given direction."""
        winning_index, weights = self._find_triangle_and_weights(direction_vector(az, el))
        tri_indices = self.triangles[winning_index]
        if not self.interpolate:
            weights = (np.arange(3) == np.argmax(weights)).astype(float)
        return tri_indices, weights

    def _filters_for(self, tri_indices, weights):
        h_L = (weights[0] * self.hrir_left[:, tri_indices[0]] +
               weights[1] * self.hrir_left[:, tri_indices[1]] +
               weights[2] * self.hrir_left[:, tri_indices[2]])

        h_R = (weights[0] * self.hrir_right[:, tri_indices[0]] +
               weights[1] * self.hrir_right[:, tri_indices[1]] +
               weights[2] * self.hrir_right[:, tri_indices[2]])

        return np.fft.rfft(h_L, n=self.N), np.fft.rfft(h_R, n=self.N)

    def process_block(self, mono_block, az, el):
        # 1. Interpolate HRIRs for the current direction
        tri_indices, weights = self.locate(az, el)
        self.last_triangle, self.last_weights = tri_indices, weights
        key = (tuple(tri_indices), tuple(np.round(weights, 6)))
        if key != self.prev_key:
            H_L, H_R = self._filters_for(tri_indices, weights)
        else:
            H_L, H_R = self.prev_H_L, self.prev_H_R

        # 2. Overlap-Save: slide the new block into the input history
        self.input_buffer = np.roll(self.input_buffer, -self.L)
        self.input_buffer[-self.L:] = mono_block
        X = np.fft.rfft(self.input_buffer)

        # 3. Fast Convolution via FFT - the last L samples are the valid linear convolution
        y_L = np.fft.irfft(X * H_L, n=self.N)[-self.L:]
        y_R = np.fft.irfft(X * H_R, n=self.N)[-self.L:]

        # 4. Crossfade from the previous filter when the direction changed
        if self.crossfade and self.prev_H_L is not None and key != self.prev_key:
            old_L = np.fft.irfft(X * self.prev_H_L, n=self.N)[-self.L:]
            old_R = np.fft.irfft(X * self.prev_H_R, n=self.N)[-self.L:]
            y_L = self.fade_out * old_L + self.fade_in * y_L
            y_R = self.fade_out * old_R + self.fade_in * y_R

        self.prev_H_L, self.prev_H_R, self.prev_key = H_L, H_R, key
        return y_L, y_R
