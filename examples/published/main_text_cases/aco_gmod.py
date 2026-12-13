"""Delta-g modulated EFM spectrum of the aCo complex (effective S = 1/2, I = 7/2).

Parameter modulation through dg; the intensity of each hyperfine line is
proportional to its resonance field B, so the eight lines differ only
slightly. The g and A values are effective estimates rather than the exact
aCo parameters, so they might not match the sample orientation; the
conclusion is unaffected. Parameters follow Liu et al., J. Am. Chem. Soc.
2025, 147, 10423 (doi:10.1021/jacs.4c17949).
"""

from dimspin import Spec, Spin, autosim


def main():
    spin = Spin(1/2, 7/2)
    spin.g = 4.0      # effective g
    spin.A = 400.0    # effective A
    spin.dg = 0.01

    spec = Spec()
    spec.method = "High_Field_Method"
    spec.sample = "Crystal_Oneside"
    spec.modtype = "param"
    spec.mwfreq = 9560.0
    spec.fieldrange = [1000.0, 2200.0]
    spec.specpoints = 1000
    spec.lw_lorentzian = 3.0
    spec.lw_gaussian = 3.0
    spec.Temperature = 5.0

    spectrum = autosim(spin, spec, show=True)
    print("spectrum shape:", spectrum.shape)


if __name__ == "__main__":
    main()
