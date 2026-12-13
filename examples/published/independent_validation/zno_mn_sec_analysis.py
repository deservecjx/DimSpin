"""EFM response of Mn defects in ZnO.

S = 5/2, I = 5/2; g = 2.0016, A = 221 MHz, D = -252 MHz. The electric field
enters through dD = kappa * E, with kappa = 20.8 rad s^-1/(V m^-1) = 3.31
Hz/(V m^-1) and E = 5e4 V/m.

The I = 0 run (A = 0) is a control that separates the five fine-structure
branches. In the real 55Mn spectrum their hyperfine sextets overlap
(5A/g muB ~ 395 G against ~180 G branch spacing), so the EFM/MFM amplitude
ratio, which equals |2mS + 1| = 4 : 2 : 0 : 2 : 4, can only be read there.
This ratio is the gamma coefficient of the phase accumulated under a dc
electric field in the Hahn-echo measurement of the reference (Eq. 3 and
Fig. 2b): it tells how strongly each coherent transition between adjacent
mS levels responds to the electric field.

Parameters from George et al., Phys. Rev. Lett. 2013, 110, 027601
(doi:10.1103/PhysRevLett.110.027601).
"""

import matplotlib.pyplot as plt
import numpy as np

from dimspin import Spec, Spin, autosim


def main():
    # I = 0 control: no hyperfine, the five branches are resolved
    spin = Spin(5/2, 0)
    spin.g = 2.0016
    spin.D = [-252, 0]

    spec = Spec()
    spec.method = "High_Field_Method"
    spec.sample = "Crystal_Oneside"
    spec.modtype = "Bmod"
    spec.Bmod = 1
    spec.mwfreq = 9708.0
    spec.fieldrange = [2500.0, 4500.0]
    spec.specpoints = 6000
    spec.lw_lorentzian = 10
    spec.lw_gaussian = 5
    spec.Temperature = 90

    mfm = autosim(spin, spec, show=False)
    field = np.asarray(spec.fieldrange)

    spin.dD = [3.31e-6 * 5e4, 0]
    spec.modtype = "param"
    efm = autosim(spin, spec, show=False)

    centers = [3105.0, 3285.0, 3464.0, 3644.0, 3823.0]
    labels = ["-5/2", "-3/2", "-1/2", "+1/2", "+3/2"]
    ratio = []
    for center in centers:
        window = (field > center - 45) & (field < center + 45)
        ratio.append(np.ptp(efm[window]) / np.ptp(mfm[window]))
    ratio = np.array(ratio)
    normalized = ratio / (ratio[1] / 2)
    print("EFM / MFM amplitude:", [round(x, 2) for x in normalized])

    # figure 1: conventional field-modulated spectrum (I = 0)
    plt.figure(figsize=(5, 3.6))
    plt.plot(field, mfm, lw=1.0, color="C0")
    plt.xlabel("Magnetic field (G)")
    plt.ylabel("MFM signal (arb. units)")
    plt.tight_layout()
    plt.show()

    # figure 2: EFM spectrum (I = 0), five resolved branches
    plt.figure(figsize=(5, 3.6))
    plt.plot(field, efm, lw=1.0, color="C3")
    plt.xlabel("Magnetic field (G)")
    plt.ylabel("EFM signal (arb. units)")
    plt.tight_layout()
    plt.show()

    # figure 3: EFM/MFM amplitude of the five branches, equal to |2mS+1|
    plt.figure(figsize=(5, 3.6))
    plt.bar(labels, normalized, color=["C0", "C0", "0.6", "C0", "C0"])
    for i, value in enumerate(normalized):
        plt.text(i, value + 0.06, "%.0f" % value, ha="center")
    plt.ylabel(r"EFM / MFM amplitude  (= $|2m_S+1|$)")
    plt.ylim(0, 4.6)
    plt.tight_layout()
    plt.show()

    # I = 5/2: predicted EFM spectrum of 55Mn with resolved hyperfine structure
    spin = Spin(5/2, 5/2)
    spin.g = 2.0016
    spin.A = 221
    spin.D = [-252, 0]
    spin.dD = [3.31e-6 * 5e4, 0]

    spec = Spec()
    spec.method = "High_Field_Method"
    spec.sample = "Crystal_Oneside"
    spec.modtype = "param"
    spec.mwfreq = 9708.0
    spec.fieldrange = [2500.0, 4500.0]
    spec.specpoints = 8000
    spec.lw_lorentzian = 10
    spec.lw_gaussian = 5
    spec.Temperature = 90

    spectrum = autosim(spin, spec, show=False)
    field = np.asarray(spec.fieldrange)

    # figure 4: predicted EFM spectrum of 55Mn (I = 5/2)
    plt.figure(figsize=(5, 3.6))
    plt.plot(field, spectrum, lw=0.8, color="C3")
    plt.xlabel("Magnetic field (G)")
    plt.ylabel("EFM signal (arb. units)")
    plt.tight_layout()
    plt.show()

    # rotation map of the same single crystal about the laboratory x axis
    spec.sample = "Crystal_Rotation"
    spec.fieldrange = [2500.0, 4500.0]
    spec.specpoints = 1600

    spectrum_map = autosim(spin, spec, show=False)
    field = np.asarray(spec.fieldrange)

    # figure 5: predicted EFM rotation map of 55Mn (I = 5/2)
    plt.figure(figsize=(5, 3.6))
    plt.pcolormesh(field, np.arange(spectrum_map.shape[0]), spectrum_map,
                   shading="auto", cmap="RdBu_r")
    plt.xlabel("Magnetic field (G)")
    plt.ylabel("Crystal rotation angle (deg)")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
