import pygame
import numpy as np
import sounddevice as sd
from spatial_parser import load_hrir_data
from dsp_engine import Spatializer
from import_export_audio import find_input_song, load_as_mono, export_recorded_session
# --- Configuration ---
BLOCK_SIZE = 512
WINDOW_WIDTH = 800
WINDOW_HEIGHT = 600
N = 1 #number of song 
# Global state for the audio callback
current_az = 0.0
current_el = 0.0
audio_play_idx = 0
recorded_L = []
recorded_R = []

def main():
    global current_az, current_el, audio_play_idx
    
    # 1. Load Data
    print("Loading SOFA file and calculating grid...")
    hrir_L, hrir_R, inv_mats, tris = load_hrir_data("D2_44K_16bit_256tap_FIR_SOFA.sofa")
    
    print("Loading input audio...")
    input_path = find_input_song(N)
    mono_samples, sample_rate = load_as_mono(input_path)
    
    # Pad audio to be a multiple of BLOCK_SIZE
    remainder = len(mono_samples) % BLOCK_SIZE
    if remainder != 0:
        mono_samples = np.pad(mono_samples, (0, BLOCK_SIZE - remainder))
        
    spatializer = Spatializer(hrir_L, hrir_R, inv_mats, tris, BLOCK_SIZE)

    # 2. Define the Audio Callback
    def audio_callback(outdata, frames, time, status):
        global audio_play_idx, current_az, current_el
        
        # Get next audio chunk
        end_idx = audio_play_idx + frames
        if end_idx > len(mono_samples):
            # Loop the track
            block = mono_samples[audio_play_idx:]
            block = np.pad(block, (0, frames - len(block)))
            audio_play_idx = 0
        else:
            block = mono_samples[audio_play_idx:end_idx]
            audio_play_idx = end_idx
            
        # Process block with current mouse angles
        out_L, out_R = spatializer.process_block(block, current_az, current_el)
        
        # Write to soundcard output
        outdata[:, 0] = out_L
        outdata[:, 1] = out_R
        
        # Save for export
        recorded_L.append(out_L.copy())
        recorded_R.append(out_R.copy())

    # 3. Setup Pygame
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Real-Time Spatial Audio Engine")
    clock = pygame.time.Clock()

    # 4. Start Audio Stream
    print("Starting audio stream...")
    stream = sd.OutputStream(
        samplerate=sample_rate, 
        blocksize=BLOCK_SIZE, 
        channels=2, 
        callback=audio_callback
    )
    stream.start()

    # 5. Main GUI Loop
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        # Get mouse position
        mx, my = pygame.mouse.get_pos()
        
        # Map X to Azimuth (0 to 360)
        current_az = (mx / WINDOW_WIDTH) * 360.0
        
        # Map Y to Elevation (-90 to 90) - Center of screen is 0
        current_el = 90.0 - (my / WINDOW_HEIGHT) * 180.0

        # Draw UI
        screen.fill((30, 30, 35))
        
        # Draw axes
        pygame.draw.line(screen, (100, 100, 100), (0, WINDOW_HEIGHT//2), (WINDOW_WIDTH, WINDOW_HEIGHT//2), 1)
        pygame.draw.line(screen, (100, 100, 100), (WINDOW_WIDTH//2, 0), (WINDOW_WIDTH//2, WINDOW_HEIGHT), 1)
        
        # Draw sound source indicator
        pygame.draw.circle(screen, (255, 100, 100), (mx, my), 15)
        
        pygame.display.flip()
        clock.tick(60) # 60 FPS

    # 6. Cleanup & Export
    stream.stop()
    stream.close()
    pygame.quit()
    
    export_recorded_session(recorded_L, recorded_R, sample_rate, input_path)

if __name__ == "__main__":
    main()