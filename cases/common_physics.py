#!/usr/bin/env python3
"""
Shared physics, Stiffened-Gas EOS, Rankine-Hugoniot jump relations,
Ranger-Nicholls scaling, analytical caustic theory (Biasiori-Poulanges & El-Rabii 2021),
non-spherical raindrop geometry (Thurai 2007 / Valeras 2026), and nonlinear KHRT
penetration formulas (Young, Cook & McFarland 2026) for Paper 7.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple


# Universal gas constant [J/(mol K)]
R_UNIVERSAL = 8.3144598


@dataclass(frozen=True)
class SGEOSFluid:
    """Stiffened-gas equation-of-state parameters."""
    name: str
    gamma: float
    pi_inf: float       # [Pa]
    cv: float = 0.0     # [J/(kg K)]
    qv: float = 0.0     # [J/kg]
    qvp: float = 0.0    # [J/(kg K)]
    rho_ref: float = 1000.0
    mu: float = 0.0     # dynamic viscosity [Pa s]

    @property
    def mfc_gamma(self) -> float:
        """MFC stores Gamma = 1 / (gamma - 1)."""
        return 1.0 / (self.gamma - 1.0)

    @property
    def mfc_pi_inf(self) -> float:
        """MFC stores Pi_inf = gamma * pi_inf / (gamma - 1)."""
        return self.gamma * self.pi_inf / (self.gamma - 1.0)

    def sound_speed(self, p: float, rho: float) -> float:
        return math.sqrt(self.gamma * (p + self.pi_inf) / rho)

    def density_from_pT(self, p: float, T: float) -> float:
        if self.cv <= 0.0:
            raise ValueError(f"cv must be > 0 to compute thermal density for {self.name}")
        return (p + self.pi_inf) / ((self.gamma - 1.0) * self.cv * T)

    def mfc_fluid_dict(self, idx: int, include_thermo: bool = False, include_visc: bool = False) -> Dict[str, object]:
        d: Dict[str, object] = {
            f"fluid_pp({idx})%gamma": self.mfc_gamma,
            f"fluid_pp({idx})%eos": "stiffened_gas",
            f"fluid_pp({idx})%pi_inf": self.mfc_pi_inf,
        }
        if include_thermo:
            d[f"fluid_pp({idx})%cv"] = self.cv
            d[f"fluid_pp({idx})%qv"] = self.qv
            d[f"fluid_pp({idx})%qvp"] = self.qvp
        if include_visc and self.mu > 0.0:
            d[f"fluid_pp({idx})%Re(1)"] = 1.0 / self.mu
        return d


# ---------------------------------------------------------------------------
# Verified SG-EOS Parameter Presets (from extracted full-text PDFs)
# ---------------------------------------------------------------------------

# 1. Damianos et al. (IJMF 2026, Table 1) — Stage I water-air gas-nuclei benchmark
WATER_DAMIANOS_2026 = SGEOSFluid(
    name="water_damianos_2026",
    gamma=4.4,
    pi_inf=5.102e8,
    cv=1816.0,
    qv=-54.9e3,
    qvp=0.0,
    rho_ref=996.55,
    mu=1.0e-3,
)

AIR_DAMIANOS_2026 = SGEOSFluid(
    name="air_damianos_2026",
    gamma=1.4,
    pi_inf=0.0,
    cv=717.5,
    qv=0.0,
    qvp=0.0,
    rho_ref=1.174,
    mu=1.85e-5,
)

# 2. Meng & Colonius (Shock Waves 2015; JFM 2018) — Stage II aerobreakup benchmark
WATER_MENG_2018 = SGEOSFluid(
    name="water_meng_2018",
    gamma=6.12,
    pi_inf=3.43e8,
    cv=1816.0,
    qv=0.0,
    qvp=0.0,
    rho_ref=1000.0,
    mu=1.0e-3,
)

AIR_MENG_2018 = SGEOSFluid(
    name="air_meng_2018",
    gamma=1.4,
    pi_inf=0.0,
    cv=717.5,
    qv=0.0,
    qvp=0.0,
    rho_ref=1.204,
    mu=1.85e-5,
)

# 3. Pelanti & Shyue (JCP 2014, Table 1) & MFC 5.0 3-fluid pTg phase-change preset
WATER_LIQ_PTG = SGEOSFluid(
    name="water_liquid_ptg",
    gamma=4267.0 / 1816.0,   # ~2.34967 (Pelanti 2014 / MFC 2D_phasechange_bubble)
    pi_inf=1.0e9,
    cv=1816.0,
    qv=-1167000.0,
    qvp=0.0,
    rho_ref=1000.0,
    mu=1.0e-3,
)

_R_VAPOR = R_UNIVERSAL / 18.01528e-3
_GAM_VAPOR = 1.4
WATER_VAP_PTG = SGEOSFluid(
    name="water_vapor_ptg",
    gamma=_GAM_VAPOR,
    pi_inf=0.0,
    cv=_R_VAPOR / (_GAM_VAPOR - 1.0),   # Matches MFC 5.0 2D_phasechange_bubble saturation curve
    qv=2030000.0,
    qvp=-23400.0,
    rho_ref=0.023,
    mu=1.0e-5,
)

_R_AIR = R_UNIVERSAL / 28.966e-3
AIR_PTG = SGEOSFluid(
    name="air_ptg",
    gamma=1.4,
    pi_inf=0.0,
    cv=_R_AIR / (1.4 - 1.0),
    qv=0.0,
    qvp=0.0,
    rho_ref=1.177,
    mu=1.85e-5,
)


@dataclass(frozen=True)
class ShockState:
    """Post-shock ideal-gas state from exact Rankine-Hugoniot jump relations."""
    Ms: float
    p1: float
    rho1: float
    c1: float
    Us: float
    p2: float
    rho2: float
    u2: float
    c2: float
    M2: float
    T2_over_T1: float


def rankine_hugoniot(Ms: float, p1: float = 101325.0, rho1: float = 1.204, gamma: float = 1.4) -> ShockState:
    """Compute exact normal-shock post-shock state moving into quiescent ideal gas."""
    if Ms <= 1.0:
        raise ValueError(f"Incident shock Mach number Ms must be > 1.0, got {Ms}")
    c1 = math.sqrt(gamma * p1 / rho1)
    Us = Ms * c1
    p2_p1 = 1.0 + (2.0 * gamma / (gamma + 1.0)) * (Ms**2 - 1.0)
    rho2_rho1 = ((gamma + 1.0) * Ms**2) / ((gamma - 1.0) * Ms**2 + 2.0)
    p2 = p2_p1 * p1
    rho2 = rho2_rho1 * rho1
    u2 = (2.0 * c1 / (gamma + 1.0)) * (Ms**2 - 1.0) / Ms
    c2 = math.sqrt(gamma * p2 / rho2)
    M2 = u2 / c2
    T2_T1 = p2_p1 / rho2_rho1
    return ShockState(
        Ms=Ms, p1=p1, rho1=rho1, c1=c1, Us=Us,
        p2=p2, rho2=rho2, u2=u2, c2=c2, M2=M2, T2_over_T1=T2_T1,
    )


def ranger_nicholls_timescale(D0: float, u_g: float, rho_l: float, rho_g: float) -> float:
    """Characteristic aerodynamic breakup time t* = (D0 / u_g) * sqrt(rho_l / rho_g)."""
    return (D0 / u_g) * math.sqrt(rho_l / rho_g)


def acoustic_transit_time(D0: float, c_l: float) -> float:
    """Stage I internal acoustic transit time tau_ac = D0 / c_l."""
    return D0 / c_l


def weber_number(rho_g: float, u_g: float, D0: float, sigma: float = 0.0728) -> float:
    return rho_g * (u_g**2) * D0 / sigma


def ohnesorge_number(mu_l: float, rho_l: float, sigma: float, D0: float) -> float:
    return mu_l / math.sqrt(rho_l * sigma * D0)


def atwood_number(rho_l: float, rho_g: float) -> float:
    return (rho_l - rho_g) / (rho_l + rho_g)


def caustic_cusp_prediction(a: float, u_a: float, u_w: float, k: int = 2) -> Tuple[float, float]:
    """
    Exact ray-tracing order-k caustic cusp coordinate x_cusp and focus time t_f
    from Biasiori-Poulanges & El-Rabii (Phys. Fluids 2021, Eqs. 18-19).
    Droplet centered at x = 0 with radius a; shock arrives at x = -a at t = 0.
    """
    n = u_w / u_a
    denom = (2 * k - 1) * n - 1.0
    x_cusp = ((-1) ** k) * n / denom * a
    t_f = (4 * k * (k - 1) * n + 1 - 2 * k) / denom * (a / u_w)
    return x_cusp, t_f


def thurai_raindrop_coeffs(D_eq_mm: float) -> Tuple[float, float, float, float]:
    """
    Thurai et al. (2007) / Valeras et al. (IJMF 2026, Eqs. 2-5) raindrop shape coefficients.
    Input: equivolumetric diameter D_eq_mm in millimeters (1.5 <= D_eq_mm <= 8.0).
    """
    d = D_eq_mm
    c1 = (0.02914 * d**2 + 0.9263 * d + 0.07791) / math.pi
    c2 = -0.01938 * d**2 + 0.4698 * d + 0.09538
    c3 = -0.06123 * d**3 + 1.3880 * d**2 - 10.41 * d + 28.34
    if d > 4.0:
        c4 = -0.01352 * d**3 + 0.2014 * d**2 - 0.8964 * d + 1.226
    else:
        c4 = 0.0
    return c1, c2, c3, c4


def thurai_raindrop_radius(x_mm: float, D_eq_mm: float) -> float:
    """Axisymmetric radial profile y(x) [mm] for -c2 <= x <= c2 (Valeras 2026, Eq. 1)."""
    c1, c2, c3, c4 = thurai_raindrop_coeffs(D_eq_mm)
    xi = x_mm / c2
    if abs(xi) >= 1.0:
        return 0.0
    arg = max(-1.0, min(1.0, x_mm / (c3 * c2)))
    return c1 * math.sqrt(1.0 - xi**2) * math.acos(arg) * (c4 * xi**2 + 1.0)


def mfc_stretch_coord(val: float, beg: float, end: float, a: float, c_a: float, c_b: float, loops: int) -> float:
    """Exact mirror of MFC's hyperbolic tangent grid stretching (src/pre_process/m_grid.f90)."""
    length = abs(end - beg)
    x = val / length
    xa = c_a / length
    xb = c_b / length
    c_mid = 2.0 * math.log(math.cosh(a * (xb - xa) / 2.0))
    for _ in range(loops):
        x = (x / a) * (a + math.log(math.cosh(a * (x - xa))) + math.log(math.cosh(a * (x - xb))) - c_mid)
    return x * length


def mfc_stretched_bounds(beg: float, end: float, a: float, c_a: float, c_b: float, loops: int) -> Tuple[float, float]:
    """Return (min_coord, max_coord) after MFC's hyperbolic tangent grid stretching."""
    s_beg = mfc_stretch_coord(beg, beg, end, a, c_a, c_b, loops)
    s_end = mfc_stretch_coord(end, beg, end, a, c_a, c_b, loops)
    return (min(s_beg, s_end), max(s_beg, s_end))
