"""Angle-dependent MFM spectra of Mn defects in ZnO.

Mn2+ substitutes Zn2+ (S = 5/2, I = 5/2) with an axial zero-field splitting
D = -252 MHz and A = 221 MHz. Turning the single crystal about the laboratory
x axis gives the angle-dependent conventional ESR spectrum at 9.708 GHz.
Parameters from George et al., Phys. Rev. Lett. 2013, 110, 027601
(doi:10.1103/PhysRevLett.110.027601).
"""

from dimspin import Spec, Spin, autosim

spin = Spin(5/2, 5/2)
spin.g = 2.0016
spin.A = 221
spin.D = [-252,0]

spec = Spec()
spec.method = "High_Field_Method"
spec.sample = 'Crystal_Rotation'
spec.modtype = "Bmod"
spec.Bmod = 1
spec.mwfreq = 9708.0
spec.fieldrange = [2500, 4500]
spec.specpoints = 800
spec.lw_lorentzian = 10
spec.lw_gaussian = 10
spec.Temperature = 90

if __name__ == '__main__':
    spectrum = autosim(spin, spec, show=True)
