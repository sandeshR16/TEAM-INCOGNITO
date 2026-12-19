"""Tissue profiles: target values, ranges and nominal operating point.

IMPORTANT: the numbers below are indicative simulation defaults. Replace them with the
literature values you cite in your project (each profile has a `source_note`).
Ranges: `optimal` = healthy band (warning outside), `safe` = hard limits (critical outside).
"""
from dataclasses import dataclass, field, asdict

CHIP_VOLUME_UL = 50.0     # active chamber volume
DO_SAT = 6.7              # mg/L, air-saturated medium at 37 C
INLET_PH_BASE = 7.55      # inlet medium pH at buffer dose 0.5
AMBIENT_C = 25.0
NOMINAL_GAS = 0.85


@dataclass
class Range:
    lo: float
    hi: float

    def contains(self, v: float) -> bool:
        return self.lo <= v <= self.hi


@dataclass
class Tissue:
    key: str
    label: str
    ph: float
    ph_optimal: Range
    ph_safe: Range
    do: float
    do_optimal: Range
    do_safe: Range
    temp: float
    temp_optimal: Range
    temp_safe: Range
    flow: float
    flow_optimal: Range
    flow_safe: Range
    source_note: str = "Indicative simulation default - replace with your cited literature value."

    # derived chip parameters so that the nominal operating point sits exactly on target
    @property
    def k_nominal(self) -> float:
        return self.flow / 60.0 / CHIP_VOLUME_UL

    @property
    def our(self) -> float:   # oxygen uptake, mg/L/s
        return self.k_nominal * (NOMINAL_GAS * DO_SAT - self.do)

    @property
    def acid(self) -> float:  # acidification, pH units/s
        return self.k_nominal * (INLET_PH_BASE - self.ph)

    def ranges(self, param: str):
        return getattr(self, f"{param}_optimal"), getattr(self, f"{param}_safe")

    def target(self, param: str) -> float:
        return getattr(self, param)

    def to_dict(self):
        d = asdict(self)
        d["derived"] = {"oxygen_uptake_mg_L_s": round(self.our, 5), "acidification_pH_s": round(self.acid, 5)}
        return d


def _t(key, label, ph, do, temp, flow, ph_o=0.1, do_o=1.2, ph_s=0.3, do_s=2.5, temp_o=0.5, temp_s=1.5, fl_o=0.25, fl_s=0.6):
    return Tissue(
        key, label,
        ph, Range(ph - ph_o, ph + ph_o), Range(ph - ph_s, ph + ph_s),
        do, Range(do - do_o, do + do_o), Range(max(0.5, do - do_s), do + do_s),
        temp, Range(temp - temp_o, temp + temp_o), Range(temp - temp_s, temp + temp_s),
        flow, Range(flow * (1 - fl_o), flow * (1 + fl_o)), Range(flow * (1 - fl_s), flow * (1 + fl_s)),
    )


TISSUES = {t.key: t for t in [
    _t("liver", "Liver (hepatic sinusoid)", 7.40, 4.0, 37.0, 60.0),
    _t("kidney", "Kidney (proximal tubule)", 7.40, 5.0, 37.0, 40.0),
    _t("lung", "Lung (alveolus)", 7.40, 6.0, 37.0, 30.0, do_o=1.0),
    _t("intestine", "Intestine (gut epithelium)", 7.40, 3.0, 37.0, 50.0, do_o=1.0, do_s=2.0),
    _t("heart", "Heart (cardiac tissue)", 7.40, 5.5, 37.0, 80.0),
]}


def get_tissue(key: str) -> Tissue:
    if key not in TISSUES:
        raise KeyError(f"unknown tissue '{key}'")
    return TISSUES[key]


PARAMS = ("ph", "do", "temp", "flow")
