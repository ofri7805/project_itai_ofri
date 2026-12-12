import os

import numpy as np

# How the HRIRs of the 3 triangle vertices are combined:
#   "barycentric" - weighted sum of the measured impulse responses (time domain)
#   "nearest"     - the measured HRIR of the closest vertex only
#   "logmag"      - weighted sum of the log-magnitude spectra plus a weighted per-ear delay,
#                   rebuilt as a minimum-phase filter (no phase cancellation between neighbours)
INTERPOLATION_MODES = ("barycentric", "nearest", "logmag")

MAG_FLOOR_DB = -50.0           # dynamic range kept in each log-magnitude (deeper notches are clipped)
DELAY_BAND_HZ = (200.0, 1500.0)  # band where the excess phase of an HRTF behaves like a pure delay
COHERENCE_EXPONENT = 2.0       # how strongly in-phase neighbours keep their complex average (see below)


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


def _cepstral_fold(n_fft):
    """Window that turns a real cepstrum into the cepstrum of the minimum-phase system."""
    fold = np.zeros(n_fft)
    fold[0] = 1.0
    fold[1:n_fft // 2] = 2.0
    fold[n_fft // 2] = 1.0
    return fold


def analyse_hrirs(hrirs, n_fft, sample_rate, floor_db=MAG_FLOOR_DB, band=DELAY_BAND_HZ, chunk=2048,
                  with_delays=True):
    """Split HRIRs (taps, positions) into log-magnitude spectra and pure delays.

    Each HRTF is modelled as H = H_min · e^(-jωτ). The minimum-phase part is fully set by the
    magnitude (its phase follows through the Hilbert relation), so only log|H| is stored.
    τ is the slope of the excess phase ∠(H / H_min) at low frequencies.
    Returns log|H| (positions, n_fft//2 + 1) as float32 and τ (positions,) in samples
    (None when with_delays is False: the delays are the slow part and can be cached).
    """
    hrirs = np.asarray(hrirs)
    positions = hrirs.shape[1]
    bins = n_fft // 2 + 1
    log_mag = np.zeros((positions, bins), dtype=np.float32)
    delays = np.zeros(positions) if with_delays else None
    fold = _cepstral_fold(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    in_band = (freqs >= band[0]) & (freqs <= band[1])
    omega = 2 * np.pi * np.arange(bins)[in_band] / n_fft
    omega_c = omega - omega.mean()

    for start in range(0, positions, chunk):
        h = hrirs[:, start:start + chunk].T.astype(np.float32)
        H = np.fft.rfft(h, n_fft, axis=1)
        mag = np.abs(H)
        floor = mag.max(axis=1, keepdims=True) * 10 ** (floor_db / 20)
        logm = np.log(np.maximum(mag, floor))
        log_mag[start:start + chunk] = logm
        if with_delays:
            H_min = np.exp(np.fft.rfft(np.fft.irfft(logm, n_fft, axis=1) * fold, axis=1))
            excess = np.unwrap(np.angle(H * np.conj(H_min)), axis=1)[:, in_band]
            slope = (excess - excess.mean(axis=1, keepdims=True)) @ omega_c / (omega_c @ omega_c)
            delays[start:start + chunk] = -slope
    return log_mag, delays


def interpolate_log_magnitude(weights, log_mag, spectra, delays, n_fft, exponent=COHERENCE_EXPONENT,
                              floor_db=MAG_FLOOR_DB):
    """Log-magnitude of the HRTF between 3 measured vertices.

    weights (..., 3); log_mag (..., 3, bins) vertex log|H|; spectra (..., 3, bins) vertex complex
    HRTFs; delays (..., 3) vertex delays in samples. With the arrival delays removed, vertices
    whose spectra are in phase are averaged as pressures (complex average, which is how waves
    superpose); where they would cancel, the log-magnitudes are averaged instead (a convex mix of
    dB values cannot create a notch). The coherence ρ = |Σ w·A| / Σ w·|A| (1 = no cancellation)
    sets the blend: ρ^exponent of the complex average. exponent=None -> pure dB average.
    """
    log_db = np.einsum('...i,...ik->...k', weights, log_mag)
    if exponent is None:
        return log_db
    k = np.arange(n_fft // 2 + 1)
    aligned = spectra * np.exp(2j * np.pi * delays[..., None] * k / n_fft)
    coherent = np.abs(np.einsum('...i,...ik->...k', weights, aligned))
    total = np.einsum('...i,...ik->...k', weights, np.abs(aligned))
    rho = np.clip(coherent / np.maximum(total, 1e-12), 0.0, 1.0) ** exponent
    floor = np.exp(log_db.max(axis=-1, keepdims=True)) * 10 ** (floor_db / 20)
    return rho * np.log(np.maximum(coherent, floor)) + (1 - rho) * log_db


def minimum_phase_filter(log_mag, delay, n_fft, length):
    """Impulse response with magnitude exp(log_mag), minimum phase, delayed by `delay` samples.

    log_mag: (..., n_fft//2 + 1), delay: (...). The fractional delay is a linear phase applied
    in the frequency domain; the result is cut to `length` taps with a short fade-out, so it
    fits the overlap-save block (filter length <= N - L + 1).
    """
    log_mag = np.asarray(log_mag, dtype=np.float64)
    cepstrum = np.fft.irfft(log_mag, n_fft, axis=-1) * _cepstral_fold(n_fft)
    k = np.arange(n_fft // 2 + 1)
    spectrum = np.exp(np.fft.rfft(cepstrum, axis=-1) - 2j * np.pi * np.multiply.outer(delay, k) / n_fft)
    h = np.fft.irfft(spectrum, n_fft, axis=-1)[..., :length].copy()
    fade = min(64, length // 4)
    h[..., -fade:] *= np.hanning(2 * fade)[fade:]
    return h


class Spatializer:
    def __init__(self, hrir_left, hrir_right, inverse_matrices, triangles, block_size=512,
                 mode="barycentric", sample_rate=44100):
        self.hrir_left = hrir_left
        self.hrir_right = hrir_right
        self.inverse_matrices = inverse_matrices
        self.triangles = triangles

        self.L = block_size
        self.M = len(hrir_left[:, 0])
        self.N = self.fft_size(self.L, self.M)
        self.sample_rate = sample_rate

        # Rendering options (can be changed between blocks)
        self.mode = mode          # one of INTERPOLATION_MODES
        self.crossfade = True     # False -> switch filters abruptly (audible clicks)

        # Log-magnitude spectra and delays for the "logmag" mode (see prepare_logmag)
        self.log_mag = None       # (2 ears, positions, N//2 + 1)
        self.delays = None        # (2 ears, positions) in samples
        if mode == "logmag":
            self.prepare_logmag()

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

    @staticmethod
    def fft_size(block_size, hrir_length):
        """Overlap-save FFT size: next power of 2 that holds a block plus an HRIR."""
        return int(2 ** np.ceil(np.log2(block_size + hrir_length - 1)))

    def prepare_logmag(self, delay_cache=None):
        """Precompute what the "logmag" mode needs.

        The per-ear delays take a few seconds for the 8802 SADIE directions; when `delay_cache`
        (a .npy path) is given they are loaded from / saved to it. The log-magnitudes are quick.
        """
        if self.log_mag is not None:
            return
        positions = self.hrir_left.shape[1]
        delays = None
        if delay_cache is not None:
            try:
                delays = np.load(delay_cache)
                if delays.shape != (2, positions):
                    delays = None
            except (OSError, ValueError):
                delays = None
        need_delays = delays is None
        left = analyse_hrirs(self.hrir_left, self.N, self.sample_rate, with_delays=need_delays)
        right = analyse_hrirs(self.hrir_right, self.N, self.sample_rate, with_delays=need_delays)
        self.log_mag = np.stack([left[0], right[0]])
        if need_delays:
            delays = np.stack([left[1], right[1]])
            if delay_cache is not None:
                try:
                    cache_dir = os.path.dirname(os.path.abspath(delay_cache))
                    if cache_dir:
                        os.makedirs(cache_dir, exist_ok=True)
                    np.save(delay_cache, delays)
                except OSError:
                    pass
        self.delays = delays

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
        if self.mode == "nearest":
            weights = (np.arange(3) == np.argmax(weights)).astype(float)
        return tri_indices, weights

    def _filters_for(self, tri_indices, weights):
        if self.mode == "logmag":
            self.prepare_logmag()
            # Interpolate the magnitude (without phase cancellation) and the arrival time of
            # each ear separately, then rebuild a minimum-phase filter with that delay
            spectra = np.stack([np.fft.rfft(h[:, tri_indices], self.N, axis=0).T
                                for h in (self.hrir_left, self.hrir_right)])
            delays = self.delays[:, tri_indices]
            log_mag = interpolate_log_magnitude(weights, self.log_mag[:, tri_indices, :], spectra, delays, self.N)
            h = minimum_phase_filter(log_mag, delays @ weights, self.N, self.N - self.L + 1)
            H = np.fft.rfft(h, n=self.N, axis=1)
            return H[0], H[1]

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
        key = (self.mode, tuple(tri_indices), tuple(np.round(weights, 6)))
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
