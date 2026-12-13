"""Electric-field shift of the Yb3+ resonance in CaWO4.

The Yb3+ ion (S = 1/2) has g = (3.93, 3.93, 1.05). An electric field along
the crystal c axis shifts the resonance through the third-order T tensor, and
turning the crystal about the laboratory x axis maps the angular dependence
of the field-induced shift at 9560 MHz. Parameters from Mims, Phys. Rev.
1965, 140, A531 (doi:10.1103/PhysRev.140.A531).
"""

from dimspin import Spec, Spin, autosim

spin = Spin(1/2, 0)
spin.g = [3.93,3.93,1.05]
spin.T = [[0,0,0,1.16e-10,4.10e-10,0],
           [0,0,0,4.10e-10,-1.16e-10,0],
           [1.03e-10,-1.03e-10,0,0,0,7.6e-12]]

spec = Spec()
spec.method = "High_Field_Method"
spec.sample = "Crystal_Rotation"
spec.modtype = "Emod"

spec.Edirection = [0,0,1]
spec.Emod = 1e7
spec.mwfreq = 9560.0
spec.fieldrange = [800.0, 6900.0]
spec.specpoints = 2000
spec.lw_lorentzian = 15
spec.lw_gaussian = 15
spec.crystal_orientation = [0,0,0]
spec.anglerange = [0,360,1]

if __name__ == '__main__':
    spectrum = autosim(spin, spec, show=True)
