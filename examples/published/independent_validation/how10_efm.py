"""Electric-field modulation of HoW10 at 9.15 GHz.

HoW10 has J = 8 and I = 7/2. A single molecule with
dB4 = 5.9e-8 * 1.5e5 MHz (E = 1.5e5 V/m) shows EFM signals at the four clock
transitions. The inversion-related partner in the
unit cell has the opposite dB4; adding the two first-harmonic spectra
cancels the linear EFM, as required by the centrosymmetric crystal. The
linear spin-electric coupling remains visible as a +/- splitting or as an
echo phase, not as a net EFM shift. Parameters as in Liu et al., Nat. Phys.
2021, 17, 1205-1209 (doi:10.1038/s41567-021-01355-4).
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
    spin.dB4 = [5.9e-8 * 1.5e5, 0, 0, 0, 0, 0, 0, 0, 0]

    spec = Spec()
    spec.method = "Adaptive_Grid_Method"
    spec.sample = "Crystal_Oneside"
    spec.modtype = "param"
    spec.mwfreq = 9150.0
    spec.fieldrange = [0.0, 3000.0]
    spec.specpoints = 800
    spec.lw_lorentzian = 20.0
    spec.lw_gaussian = 20.0
    spec.Temperature = 5.0
    spec.crystal_orientation = [0.0, 38 * pi / 180, 45 * pi / 180]
    spec.min_width = 0.1

    # one molecule: E = 1.5e5 V/m
    single = autosim(spin, spec, show=False)

    # inversion-related partner: opposite dB4, so the first-order EFM cancels
    spin.dB4 = [-5.9e-8 * 1.5e5, 0, 0, 0, 0, 0, 0, 0, 0]
    pair = autosim(spin, spec, show=False) + single

    field = np.linspace(spec.fieldrange[0], spec.fieldrange[-1], spec.specpoints)
    print("max |single|:", np.abs(single).max())
    print("max |pair|:  ", np.abs(pair).max())

    plt.figure(figsize=(5, 3.6))
    plt.plot(field, single, lw=0.8, color="C0", label="Without inversion")
    plt.plot(field, pair, lw=0.8, color="C3", label="Actual sample")
    plt.xlabel("Magnetic field (G)")
    plt.ylabel("EFM intensity (arb. units)")
    plt.legend()
    plt.tight_layout()
    plt.ylim(-0.1e-9, 0.5e-9)
    plt.show()


if __name__ == "__main__":
    main()
