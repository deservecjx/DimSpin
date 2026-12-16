"""Resonance-field root finding and transition intensities.

Public entry points: find_root_Bmod, find_root_Emod and find_root_param, plus
transition_probability and population_difference for line intensities. The
module is shared by the high-field, adaptive-grid and eigenfield methods.

Energies are in MHz and fields in G.
"""

import warnings

import numpy as np

from .Spin_Operators import Sx_get, Sy_get, Sz_get
from .Team_Zeeman import MU_B_H

# Smallest dimensionless effective slope for the frequency-to-field factor.
FREQ2FIELD_MIN_G = 1e-3
_DEGENERACY_TOL_MHZ = 1e-6
_FD_STEP_G = 1e-3


def transition_probability(S, I, g, eigvecs, jj, kk, parallel=False):
    """
    Inputs: electron and nuclear spins; 3x3 g matrix; eigenvectors at the
    resonance field; level indices jj and kk; whether the microwave field is
    parallel to the static field.

    Returns: the squared matrix element ``|<kk|H1|jj>|^2``.

    Notes: the first row of ``g`` is used when the microwave field is
    perpendicular to the static field (the laboratory x axis), and the third
    row when ``parallel=True`` (B1 along the static field, laboratory z axis).
    """
    Sx = Sx_get(S, I)
    Sy = Sy_get(S, I)
    Sz = Sz_get(S, I)
    row = g[2] if parallel else g[0]
    H1 = row[0] * Sx + row[1] * Sy + row[2] * Sz
    element = np.dot(np.dot(eigvecs[:, kk].T.conjugate(), H1), eigvecs[:, jj])
    return np.absolute(element) ** 2


def population_difference(eigvals, jj, kk, Temperature):
    """
    Inputs: eigenvalues at the resonance field (MHz); level indices jj and kk;
    temperature (K).

    Returns: the normalized Boltzmann population difference between jj and kk.

    Notes: ``h / k_B`` is applied per MHz.
    """
    k_B = 1.380649e-23
    h_per_mhz = 6.626e-28
    beta = h_per_mhz / (k_B * Temperature)
    factors = np.exp(-(np.asarray(eigvals, dtype=float) - np.min(eigvals)) * beta)
    return (factors[jj] - factors[kk]) / factors.sum()


def _is_degenerate(eigvals, idx):
    """Return whether level idx is degenerate with another level."""
    for k, value in enumerate(eigvals):
        if k != idx and abs(value - eigvals[idx]) < _DEGENERACY_TOL_MHZ:
            return True
    return False


def freq2field_factor(eigvals, eigvecs, jj, kk, H, H_grad, min_g=FREQ2FIELD_MIN_G):
    """
    Inputs: eigenvalues and eigenvectors at the resonance field (MHz); level
    indices jj and kk; Hamiltonian (MHz) and its field derivative dH/dB (MHz/G);
    minimum dimensionless effective slope.

    Returns: the generalized frequency-to-field factor 1/g, or None when the
    transition should be skipped.

    Notes: g is the dimensionless generalized Aasa-Vanngard slope
    |<kk|dH/dB|kk> - <jj|dH/dB|jj>| / (mu_B/h). When either level is
    degenerate, the Hellmann-Feynman theorem does not apply and a central
    finite difference of the eigenvalue gap is used instead. Below ``min_g``
    a RuntimeWarning is issued and None is returned.
    """
    if _is_degenerate(eigvals, jj) or _is_degenerate(eigvals, kk):
        shift = _FD_STEP_G * H_grad
        e_plus = np.linalg.eigvalsh(H + shift)
        e_minus = np.linalg.eigvalsh(H - shift)
        slope = ((e_plus[kk] - e_plus[jj]) - (e_minus[kk] - e_minus[jj])) / (2.0 * _FD_STEP_G)
    else:
        vu = eigvecs[:, kk]
        vj = eigvecs[:, jj]
        slope = np.real(np.vdot(vu, H_grad @ vu) - np.vdot(vj, H_grad @ vj))
    effective_g = abs(slope) / MU_B_H
    if effective_g < min_g:
        warnings.warn(
            "Near-zero dE/dB (clock transition or level anticrossing): the "
            "frequency-to-field conversion factor diverges, so this transition "
            "is skipped. Consider frequency-domain broadening or set "
            "Spec.freq2field = False.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    return 1.0 / effective_g


def _brentq(f, a, b, xtol, rtol, maxiter=100):
    """
    Inputs: bracketing function f; endpoints a and b with residuals of opposite
    sign; absolute and relative tolerances; iteration limit.

    Returns: a root of f in [a, b].

    Notes: self-contained Brent implementation; it avoids importing scipy.optimize
    inside worker processes,thereby significantly improving computational efficiency.
    """
    xpre = a * 1.0
    xcur = b * 1.0
    fpre = f(xpre)
    fcur = f(xcur)
    if fpre * fcur > 0:
        raise ValueError("f(a) and f(b) must have different signs")
    if fpre == 0:
        return xpre
    if fcur == 0:
        return xcur

    xblk = 0.0
    fblk = 0.0
    spre = 0.0
    scur = 0.0

    for _ in range(maxiter):
        if fpre * fcur < 0:
            xblk = xpre
            fblk = fpre
            spre = scur = xcur - xpre
        if abs(fblk) < abs(fcur):
            xpre = xcur
            xcur = xblk
            xblk = xpre
            fpre = fcur
            fcur = fblk
            fblk = fpre

        delta = (xtol + rtol * abs(xcur)) / 2
        sbis = (xblk - xcur) / 2
        if fcur == 0 or abs(sbis) < delta:
            return xcur

        if abs(spre) > delta and abs(fcur) < abs(fpre):
            if xpre == xblk:
                stry = -fcur * (xcur - xpre) / (fcur - fpre)
            else:
                dpre = (fpre - fcur) / (xpre - xcur)
                dblk = (fblk - fcur) / (xblk - xcur)
                stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            if 2 * abs(stry) < min(abs(spre), 3 * abs(sbis) - delta):
                spre = scur
                scur = stry
            else:
                spre = sbis
                scur = sbis
        else:
            spre = sbis
            scur = sbis

        xpre = xcur
        fpre = fcur
        if abs(scur) > delta:
            xcur += scur
        else:
            xcur += (delta if sbis > 0 else -delta)
        fcur = f(xcur)

    return xcur


def _find_root(func, field_left, field_right, fa, fb, xtol, rtol):
    """
    Inputs: residual function; bracket endpoints; precomputed endpoint
    residuals fa and fb, which may be None; tolerances.

    Returns: the root found by :func:`_brentq`.

    Notes: fa/fb are computed by the caller from the end eigenvalues,
    so the bracket ends are not diagonalized again.
    """
    def f(x):
        if fa is not None and x == field_left:
            return fa
        if fb is not None and x == field_right:
            return fb
        return func(x)
    return _brentq(f, field_left, field_right, xtol, rtol)


def _root_record(spin, mwFreq, set_field, field_left, field_right, jj, kk,
                 Temperature, fa, fb, xtol, parallel=False, freq2field=True):
    """
    Inputs: Spin object; microwave frequency (MHz); callable that sets the
    field-dependent Hamiltonian; bracket endpoints; level indices jj and kk;
    temperature (K); endpoint residuals; absolute tolerance; whether the
    microwave field is parallel to the static field; whether to compute the
    frequency-to-field factor.

    Returns: (field, jj, kk, intensity, factor), or None when the transition
    probability is zero or the factor is singular.
    """
    def residual(x):
        set_field(x)
        eigvals = np.linalg.eigvalsh(spin.H_total)
        return np.abs(eigvals[kk] - eigvals[jj]) - mwFreq

    field = _find_root(residual, field_left, field_right, fa, fb, xtol=xtol, rtol=1e-6)
    set_field(field)
    eigvals, eigvecs = np.linalg.eigh(spin.H_total)
    probability = transition_probability(spin.S, spin.I, spin.g1, eigvecs, jj, kk,
                                         parallel=parallel)
    if probability > 0.0:
        difference = population_difference(eigvals, jj, kk, Temperature)
        factor = 1.0
        if freq2field:
            factor = freq2field_factor(eigvals, eigvecs, jj, kk,
                                       spin.H_total, spin.H_B_grad)
            if factor is None:
                return None
        return (field, jj, kk, probability * difference, factor)
    return None


def find_root_Emod(spin, mwFreq, EF, field_left, field_right, jj, kk,
                   modulation_symbol, Temperature, fa=None, fb=None, parallel=False,
                   freq2field=True):
    """
    Inputs: Spin object; microwave frequency (MHz); electric-field vector EF;
    bracket endpoints; level indices jj and kk; modulation_symbol ("positive"
    or "negative"); temperature (K); optional endpoint residuals; whether the
    microwave field is parallel to the static field; whether to compute the
    frequency-to-field factor.

    Returns: (field, jj, kk, intensity, factor), or None when the transition
    probability is zero or the factor is singular.

    Notes: the absolute tolerance is 0.01 G, well below the field resolution.
    """
    return _root_record(
        spin, mwFreq,
        lambda x: spin.modulate_E_T(x, EF, modulation_symbol),
        field_left, field_right, jj, kk, Temperature, fa, fb, xtol=0.01,
        parallel=parallel, freq2field=freq2field,
    )


def find_root_Bmod(spin, mwFreq, Bmod, field_left, field_right, jj, kk,
                   modulation_symbol, Temperature, fa=None, fb=None, parallel=False,
                   freq2field=True):
    """
    Inputs: Spin object; microwave frequency (MHz); modulated field Bmod (G);
    bracket endpoints; level indices jj and kk; modulation_symbol ("positive"
    or "negative"); temperature (K); optional endpoint residuals; whether the
    microwave field is parallel to the static field; whether to compute the
    frequency-to-field factor.

    Returns: (field, jj, kk, intensity, factor), or None when the transition
    probability is zero or the factor is singular.

    Notes: the absolute tolerance is 0.05 G, about 0.14 MHz.
    """
    return _root_record(
        spin, mwFreq,
        lambda x: spin.modulate_B(x, Bmod, modulation_symbol),
        field_left, field_right, jj, kk, Temperature, fa, fb, xtol=0.05,
        parallel=parallel, freq2field=freq2field,
    )


def find_root_param(spin, mwFreq, field_left, field_right, jj, kk,
                    modulation_symbol, Temperature, fa=None, fb=None, parallel=False,
                    freq2field=True):
    """
    Inputs: Spin object; microwave frequency (MHz); bracket endpoints; level
    indices jj and kk; modulation_symbol ("positive" or "negative");
    temperature (K); optional endpoint residuals; whether the microwave field
    is parallel to the static field; whether to compute the frequency-to-field
    factor.

    Returns: (field, jj, kk, intensity, factor), or None when the transition
    probability is zero or the factor is singular.

    Notes: the absolute tolerance is 0.01 G,  well below the field resolution.
    """
    return _root_record(
        spin, mwFreq,
        lambda x: spin.modulate_param(x, modulation_symbol),
        field_left, field_right, jj, kk, Temperature, fa, fb, xtol=0.01,
        parallel=parallel, freq2field=freq2field,
    )
