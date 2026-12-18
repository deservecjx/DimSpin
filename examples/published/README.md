# Published examples

These scripts are based on parameter sets and experimental conditions reported
in the literature. They are grouped by their role in the accompanying paper:

- `main_text_cases/` — systems analysed in detail in the main text.
- `independent_validation/` — systems studied by other groups. These scripts
  take the published spin Hamiltonian as a starting point and extend the
  analysis, most often by predicting the electric-field-modulated (EFM)
  spectrum. They are therefore not intended as literal reproductions of the
  original figures, but as an independent test of the code on unfamiliar
  systems, with the published data providing the reference point.

Install the release used for these examples with

```bash
pip install DimSpin==0.3.0
```

Run any script from the repository root, for example

```bash
python examples/published/independent_validation/how10_mfm.py
```

All parameters are in MHz and fields in Gauss.

## Overview

| Script | System | Spin, I | Modulation | Reference | Demonstrates |
| --- | --- | --- | --- | --- | --- |
| `main_text_cases/aco_gmod.py` | aCo complex | 1/2, 7/2 | `param` dg | Liu et al., J. Am. Chem. Soc. 2025, 147, 10423 (doi:10.1021/jacs.4c17949) | dg-modulated EFM; hyperfine intensities scale with B |
| `main_text_cases/aco_amod.py` | aCo complex | 1/2, 7/2 | `param` dA | Liu et al., J. Am. Chem. Soc. 2025, 147, 10423 (doi:10.1021/jacs.4c17949) | dA-modulated EFM; hyperfine intensities scale with mI |
| `main_text_cases/tmcm_mn_mfm.py` | TMCM-Mn | 5/2, 5/2 | `Bmod` | Liu et al., J. Am. Chem. Soc. 2024, 146, 19397 (doi:10.1021/jacs.4c05655) | angle-dependent MFM of the two Mn sites |
| `main_text_cases/tmcm_mn_efm.py` | TMCM-Mn | 5/2, 5/2 | `param` dD | Liu et al., J. Am. Chem. Soc. 2024, 146, 19397 (doi:10.1021/jacs.4c05655) | angle-dependent EFM from a tilted dD tensor |
| `main_text_cases/ce_powder_mfm.py` | Ce(III) complex | 1/2, 0 | `Bmod` | Song et al., Angew. Chem. Int. Ed. 2025, 64, e202513081 (doi:10.1002/anie.202513081) | powder MFM |
| `main_text_cases/ce_powder_efm.py` | Ce(III) complex | 1/2, 0 | `Emod` (Tx, Ty) | Song et al., Angew. Chem. Int. Ed. 2025, 64, e202513081 (doi:10.1002/anie.202513081) | powder EFM; inversion-related partners cancel to first order |
| `independent_validation/mn_me6tren_powder.py` | [Mn(Me6tren)Cl]ClO4 | 5/2, 5/2 | `Bmod` | Vaganov et al., Nat. Chem. 2025, 17, 1903-1909 (doi:10.1038/s41557-025-01926-5) | X-band CW powder spectrum at 1% dilution |
| `independent_validation/mn_me6tren_sec.py` | [Mn(Me6tren)Cl]ClO4 | 5/2, 5/2 | `Emod` (R) | Vaganov et al., Nat. Chem. 2025, 17, 1903-1909 (doi:10.1038/s41557-025-01926-5) | electric-field orientation dependence of the SEC |
| `independent_validation/cawo4_ce_efm.py` | CaWO4:Ce | 1/2, 0 | `Emod` (T) | Mims, Phys. Rev. 1965, 140, A531 (doi:10.1103/PhysRev.140.A531) | electric-field shift and its angular dependence |
| `independent_validation/cawo4_er_efm.py` | CaWO4:Er | 1/2, 0 | `Emod` (T) | Mims, Phys. Rev. 1965, 140, A531 (doi:10.1103/PhysRev.140.A531) | electric-field shift and its angular dependence |
| `independent_validation/cawo4_nd_efm.py` | CaWO4:Nd | 1/2, 0 | `Emod` (T) | Mims, Phys. Rev. 1965, 140, A531 (doi:10.1103/PhysRev.140.A531) | electric-field shift and its angular dependence |
| `independent_validation/cawo4_yb_efm.py` | CaWO4:Yb | 1/2, 0 | `Emod` (T) | Mims, Phys. Rev. 1965, 140, A531 (doi:10.1103/PhysRev.140.A531) | electric-field shift and its angular dependence |
| `independent_validation/zno_mn_mfm.py` | ZnO:Mn | 5/2, 5/2 | `Bmod` | George et al., Phys. Rev. Lett. 2013, 110, 027601 (doi:10.1103/PhysRevLett.110.027601) | angle-dependent MFM |
| `independent_validation/zno_mn_sec_analysis.py` | ZnO:Mn | 5/2, 5/2 | `Bmod` + `param` dD | George et al., Phys. Rev. Lett. 2013, 110, 027601 (doi:10.1103/PhysRevLett.110.027601) | I = 0 control; EFM/MFM ratio 4:2:0:2:4; predicted EFM spectrum |
| `independent_validation/how10_mfm.py` | HoW10 | J = 8, 7/2 | `Bmod` | Liu et al., Nat. Phys. 2021, 17, 1205-1209 (doi:10.1038/s41567-021-01355-4) | four clock transitions; non-clock line near 2600 G |
| `independent_validation/how10_efm.py` | HoW10 | J = 8, 7/2 | `param` dB4 | Liu et al., Nat. Phys. 2021, 17, 1205-1209 (doi:10.1038/s41567-021-01355-4) | single-molecule EFM; inversion-related pair cancels |

Detailed descriptions of all cases are given in the accompanying article.
