"""X-band continuous-wave ESR powder spectrum of [Mn(Me6tren)Cl]ClO4.

S = 5/2 and I = 5/2 with an axial easy-axis zero-field splitting
(D = -5036.5 MHz, A = 218 MHz, g = 2.0). The 55Mn hyperfine coupling splits
every fine-structure transition into six lines. The powder pattern is
recorded on a 1% Mn-in-Zn diluted sample at 90 K. Parameters from Nature
Chemistry 2025, 17, 1903-1909 (doi:10.1038/s41557-025-01926-5).
"""


from dimspin import Spec, Spin, autosim

spin = Spin(5/2, 5/2)
spin.g = 2.0
spin.A = 218
spin.D = [-5036.5,0]

spec = Spec()
spec.method = "Adaptive_Grid_Method"
spec.sample = 'Powder'
spec.modtype = "Bmod"
spec.Bmod = 1
spec.mwfreq = 9600.0
spec.fieldrange = [00.0, 9000.0]
spec.specpoints = 800
spec.npowder = 5000
spec.lw_lorentzian = 10
spec.lw_gaussian = 10
spec.Temperature = 90

if __name__ == '__main__':
    spectrum = autosim(spin, spec, show=True)
