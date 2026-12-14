"""Electric-field orientation dependence of the spin-electric coupling in [Mn(Me6tren)Cl]ClO4.

S = 5/2 and I = 5/2 with an axial easy-axis zero-field splitting
(D = -5036.5 MHz, A = 218 MHz, g = 2.0). The magnetic field stays parallel to
the Mn-Cl bond, and the electric field is turned in the plane containing that
bond. The first-order SEC shifts D in proportion to the field projection on
the bond, so the sign and size of the EFM signal reproduce the angular
dependence of delta-D/E in Fig. 2e of the reference, showing that electric
field modulation recovers the same SEC as the echo-phase measurements.
Parameters from Nature Chemistry 2025, 17, 1903-1909
(doi:10.1038/s41557-025-01926-5).
"""

import matplotlib.pyplot as plt
import numpy as np
from numpy import pi

from dimspin import Spec, Spin, autosim
from dimspin.Rodrigues_Rotation import rotation_matrix

spin = Spin(5/2, 5/2)
spin.g = 2.0
spin.A = 218
spin.D = [-5036.5,0]
spin.R = [[0,0.42e-6,0.42e-6,0.42e-6,-0.42e-6],
          [0,-0.42e-6,0.42e-6,-0.42e-6,-0.42e-6],
          [0.42e-6,0,0,0,0]]

spec = Spec()
spec.method = "Adaptive_Grid_Method"
spec.sample = "Crystal_Oneside"
spec.modtype = "Emod"

spec.mwfreq = 34000.0
spec.fieldrange = [3000.0, 20000.0]
spec.Emod = 2e5
spec.Edirection = [0,0,1]
spec.specpoints = 800
spec.lw_lorentzian = 10
spec.lw_gaussian = 10
spec.Temperature = 3.5
spec.crystal_orientation = [0,0,0]
spec.anglerange = [-30,210,1]

def main():
    ''' The package's Crystal_Rotation mode turns the sample and the E-field
        together. The literature case simulated here rotates only the E-field
        about the x_l-axis while the sample (tensor frames and crystal
        orientation) stays fixed, so Edirection is rotated by hand.'''
    rot_axis = np.array([1.0, 0.0, 0.0])
    E0 = np.asarray(spec.Edirection, dtype=float)
    start, stop, step = spec.anglerange
    angles = np.linspace(start, stop, int((stop - start) / step) + 1)

    spectra = np.zeros((angles.size, spec.specpoints))
    for i, angle in enumerate(angles):
        spec.Edirection = rotation_matrix(rot_axis, angle * pi / 180) @ E0
        spectra[i] = autosim(spin, spec, show=False)

    ''' Under E-field modulation every resonance appears as a pair of lobes with
        opposite signs. The first extremum of the rightmost band (a hyperfine
        multiplet) is proportional to the linear SEC (spin-electric coupling)
        intensity, delta D/E. Its sign reverses when the E-field projection on
        the crystal axes changes sign.'''
    band = find_rightmost_peak_band(spec.fieldrange, np.abs(spectra).max(axis=0))
    peak_value = np.array([first_extremum_in_band(row, spec.fieldrange, band)[1]
                           for row in spectra])

    fig, ax = plt.subplots()
    ax.plot(angles, peak_value, 'o-', color=spec.linecolor, markersize=3)
    ax.axhline(0, color='black', linewidth=0.5)
    ax.set_xlabel('Electric-field Orientation (deg)')
    ax.set_ylabel(r'Extremum intensity $\propto$ δD/E (arb. units)')
    plt.show()


def find_rightmost_peak_band(field, envelope):
    """Return the (start, end) indices of the rightmost peak band.

    Notes: a 600 G moving average of the envelope bridges the hyperfine
    splitting inside the band, so the 1% threshold selects the band as a
    whole rather than individual lines.
    """
    step = field[1] - field[0]
    width = max(1, int(round(600.0 / step)))  # 600 G smoothing across the hyperfine splitting
    smooth = np.convolve(envelope, np.ones(width) / width, mode='same')
    above = smooth > 0.01 * smooth.max()
    end = np.flatnonzero(above)[-1]
    start = end
    while start > 0 and above[start - 1]:
        start -= 1
    return start, end


def first_extremum_in_band(row, field, band):
    """Return (field, signed intensity) of the first extremum inside the band
    along increasing field.

    Notes: each line of the band is a pair of lobes with opposite signs. The
    first extremum is taken with its sign because it measures the linear SEC
    intensity, delta-D/E; the plain maximum would lose the sign information.
    The largest-magnitude point is used as a fallback when no interior
    extremum exists.
    """
    start, end = band
    seg = row[start:end + 1]
    slope = np.diff(seg)
    extrema = np.flatnonzero(slope[:-1] * slope[1:] < 0) + 1
    k = extrema[0] if extrema.size else int(np.argmax(np.abs(seg)))
    return field[start + k], row[start + k]


if __name__ == '__main__':
    import logging
    logging.basicConfig(level=logging.ERROR)
    main()
