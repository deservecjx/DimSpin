"""Clock-transition EPR spectrum of HoW10 at 9.15 GHz.

HoW10 ([Ho(W5O18)2]^9-) has J = 8 and I = 7/2. The parameters are taken from
Liu et al., Nat. Phys. 2021, 17, 1205-1209 (doi:10.1038/s41567-021-01355-4).
The field is tilted by 38 deg from the easy axis.

The tetragonal B4^4 term mixes mJ = +/-4 and produces four clock transitions
between 0.03 and 0.21 T. The line near 2600 G is a non-clock |7> -> |8>
transition: it also crosses the microwave frequency, but dephases quickly in
the echo experiment and is not observed there. The spectrum is integrated to
compare with the echo-detected absorption of the published figure.
"""

import matplotlib.pyplot as plt
import numpy as np
from numpy import pi

from dimspin import Spec, Spin, autosim


def main():
    spin = Spin(8, 7/2)
    spin.g = 1.25
    spin.A = 830
    spin.B2 = [0, 0, 18000, 0, 0]
    spin.B4 = [94.20, 0, 0, 0, 209, 0, 0, 0, 0]
    spin.B6 = [0, 0, 0, 0, 0, 0, 1.53, 0, 0, 0, 0, 0, 0]

    spec = Spec()
    spec.method = "Adaptive_Grid_Method"
    spec.sample = "Crystal_Oneside"
    spec.modtype = "Bmod"
    spec.Bmod = 1.0
    spec.mwfreq = 9150.0
    spec.fieldrange = [0.0, 3000.0]
    spec.specpoints = 800
    spec.lw_lorentzian = 20.0
    spec.lw_gaussian = 20.0
    spec.Temperature = 5.0
    spec.crystal_orientation = [0.0, 38 * pi / 180, 45 * pi / 180]
    spec.min_width = 0.1

    spectrum = autosim(spin, spec, show=False)
    field = np.linspace(spec.fieldrange[0], spec.fieldrange[-1], spec.specpoints)
    absorption = np.cumsum(spectrum) * (field[-1] - field[0])

    plt.figure(figsize=(5, 3.6))
    plt.plot(field, absorption, lw=0.8, color="C3")
    plt.xlabel("Magnetic field (G)")
    plt.ylabel("Intensity (arb. units)")
    plt.tight_layout()
    plt.show()
    print("absorption shape:", absorption.shape)


if __name__ == "__main__":
    main()
