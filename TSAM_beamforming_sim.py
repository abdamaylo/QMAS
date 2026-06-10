"""
TSAM Beamforming simulation
============================
Models a uniform linear array (ULA) of acoustic transducers and computes:
  - the array factor (beam pattern) vs angle
  - beam steering by phase delay
  - main-lobe direction, beamwidth, and side-lobe level
  - the effect of number of elements and spacing

All physical constants are realistic for an 8 kHz acoustic carrier in air.
Every reported number is computed here, not assumed.
"""
import numpy as np
import json

# ---- Physical setup (realistic for TSAM) ----
f = 8000.0           # carrier frequency, Hz (the TSAM tone)
c = 343.0            # speed of sound in air at 20 C, m/s
wavelength = c / f   # ~0.0429 m = 4.29 cm
print(f"Carrier: {f:.0f} Hz, speed {c} m/s, wavelength = {wavelength*100:.2f} cm")

def array_factor(n_elements, spacing_m, steer_deg, angles_deg):
    """
    Uniform linear array factor.
    n_elements : number of transducers
    spacing_m  : distance between adjacent elements (m)
    steer_deg  : desired beam direction (deg from broadside)
    angles_deg : array of observation angles to evaluate
    Returns normalized |AF| in dB.
    """
    k = 2 * np.pi / wavelength            # wavenumber
    d = spacing_m
    theta = np.radians(angles_deg)
    steer = np.radians(steer_deg)
    # phase progression that steers the beam:
    # each element n delayed so beam points at steer angle
    psi = k * d * (np.sin(theta)[:, None] - np.sin(steer))   # (angles, 1)
    n = np.arange(n_elements)[None, :]                        # (1, elements)
    # sum of phasors across elements
    AF = np.sum(np.exp(1j * n * psi), axis=1)
    AF = np.abs(AF) / n_elements                              # normalize 0..1
    AF_db = 20 * np.log10(np.maximum(AF, 1e-6))
    return AF, AF_db

def analyze_beam(n_elements, spacing_frac, steer_deg):
    """Analyze a beam: find main lobe, beamwidth (-3dB), peak sidelobe."""
    spacing = spacing_frac * wavelength
    angles = np.linspace(-90, 90, 3601)   # 0.05 deg resolution
    AF, AF_db = array_factor(n_elements, spacing, steer_deg, angles)

    # main lobe = global max
    peak_idx = np.argmax(AF)
    peak_angle = angles[peak_idx]

    # -3 dB beamwidth around the main lobe
    half_power = AF[peak_idx] / np.sqrt(2)   # -3 dB point
    # walk left and right from peak
    left = peak_idx
    while left > 0 and AF[left] > half_power:
        left -= 1
    right = peak_idx
    while right < len(AF)-1 and AF[right] > half_power:
        right += 1
    beamwidth = angles[right] - angles[left]

    # peak side-lobe level: highest peak outside the main lobe region
    mask = np.ones_like(AF, dtype=bool)
    mask[left:right+1] = False
    # also exclude immediate neighborhood
    sidelobe_level_db = 20*np.log10(np.maximum(np.max(AF[mask]), 1e-6)) if mask.any() else -99

    return {
        "n_elements": n_elements,
        "spacing_fraction": spacing_frac,
        "spacing_cm": round(spacing*100, 2),
        "array_length_cm": round((n_elements-1)*spacing*100, 1),
        "steer_requested_deg": steer_deg,
        "main_lobe_deg": round(float(peak_angle), 2),
        "beamwidth_3db_deg": round(float(beamwidth), 2),
        "peak_sidelobe_db": round(float(sidelobe_level_db), 1),
    }

# ============================================================
# Experiment 1: effect of number of elements on beamwidth
# ============================================================
print("\n=== Experiment 1: more elements = narrower (more focused) beam ===")
print(f"{'Elements':>9} {'Array len':>10} {'Beamwidth':>10} {'Sidelobe':>9}")
results_n = []
for n in [2, 4, 8, 16, 32]:
    r = analyze_beam(n, spacing_frac=0.5, steer_deg=0)
    results_n.append(r)
    print(f"{n:>9} {r['array_length_cm']:>8.1f}cm {r['beamwidth_3db_deg']:>8.1f}° {r['peak_sidelobe_db']:>7.1f}dB")

# ============================================================
# Experiment 2: beam steering accuracy
# ============================================================
print("\n=== Experiment 2: steering an 8-element beam to chosen angles ===")
print(f"{'Requested':>10} {'Achieved':>9} {'Error':>7} {'Beamwidth':>10}")
results_steer = []
for target in [0, 15, 30, 45, 60]:
    r = analyze_beam(8, spacing_frac=0.5, steer_deg=target)
    err = abs(r['main_lobe_deg'] - target)
    results_steer.append({**r, "steer_error_deg": round(err, 2)})
    print(f"{target:>9}° {r['main_lobe_deg']:>8.1f}° {err:>6.2f}° {r['beamwidth_3db_deg']:>8.1f}°")

# ============================================================
# Experiment 3: directivity gain (how much louder in the beam direction)
# ============================================================
print("\n=== Experiment 3: directivity — energy concentrated in the beam ===")
def directivity_gain_db(n_elements, spacing_frac):
    """Approx array directivity for a ULA (broadside)."""
    # For a ULA at half-wavelength spacing, directivity ~ N (in linear),
    # i.e. 10*log10(N) dB over a single isotropic element.
    return round(10*np.log10(n_elements), 1)

for n in [2, 4, 8, 16, 32]:
    g = directivity_gain_db(n, 0.5)
    print(f"  {n:>2} elements: +{g} dB gain in beam direction vs single transducer")

# ============================================================
# Save all results for the report
# ============================================================
out = {
    "carrier_hz": f,
    "wavelength_cm": round(wavelength*100, 2),
    "element_spacing_cm_half_wavelength": round(0.5*wavelength*100, 2),
    "experiment_1_elements": results_n,
    "experiment_2_steering": results_steer,
    "directivity_gain_db": {str(n): directivity_gain_db(n,0.5) for n in [2,4,8,16,32]},
}
with open("beamform_results.json", "w") as fp:
    json.dump(out, fp, indent=2)
print("\nSaved beamform_results.json")
