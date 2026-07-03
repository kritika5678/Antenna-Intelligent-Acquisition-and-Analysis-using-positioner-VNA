import os
import sys
sys.path.insert(0, os.path.abspath('src'))
from core.engine import load_file
from core.radiation import resample_gain_cuts, spherical_surface_from_cuts
import numpy as np

rec = load_file("data/samples/3DAllFreqRadPatter.csv")
if rec.get("error"):
    print("Error loading:", rec["error"])
else:
    print("Loaded type:", rec["dtype"])
    cube = rec["cube"]
    peak_vs_freq = cube.max(axis=(0, 1))
    freq_idx = int(np.argmax(peak_vs_freq))
    
    gain_slice = cube[:, :, freq_idx]
    print("Gain slice shape:", gain_slice.shape)
    print("Phi shape:", rec["phi_azs"].shape, "Elev shape:", rec["elevs"].shape)
    
    try:
        azimuth, elevation, gain = resample_gain_cuts(
            rec["phi_azs"], rec["elevs"], gain_slice)
        print("Resampled shapes:", azimuth.shape, elevation.shape, gain.shape)
        
        x, y, z, radius = spherical_surface_from_cuts(azimuth, elevation, gain)
        print("Spherical shapes:", x.shape, y.shape, z.shape)
    except Exception as e:
        import traceback
        traceback.print_exc()

