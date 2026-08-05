"""
logic_engine.py
First-Order Logic Inference Engine — mirrors risk_rules.pl

Implements:
  - NEWS2 clinical scoring (6 parameters, 0-3 each)
  - SIRS criteria evaluation
  - Organ dysfunction detection
  - Backward chaining risk classification
  - ICU admission policy rules
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class PatientFacts:
    patient_id: str
    vitals: Dict[str, float]


@dataclass
class RiskResult:
    patient_id: str

    # NEWS2 subscores
    news_rr:   int = 0
    news_spo2: int = 0
    news_sbp:  int = 0
    news_hr:   int = 0
    news_temp: int = 0
    news_gcs:  int = 0
    news_total: int = 0

    # SIRS criteria
    sirs_temperature: bool = False
    sirs_heart_rate:  bool = False
    sirs_respiratory: bool = False
    sirs_wbc:         bool = False
    sirs_count:       int  = 0

    # Organ dysfunction
    organ_dysfunction:   bool = False
    acute_kidney_injury: bool = False
    hemodynamic_instability: bool = False
    respiratory_failure_risk: bool = False

    # High-level diagnoses
    sepsis_suspected:      bool = False
    septic_shock_suspected: bool = False

    # Classification
    requires_icu:         bool = False
    risk_level:           str  = "Low"      # Low / Medium / High / Critical
    risk_level_int:       int  = 0          # 0-3
    readmission_risk:     bool = False
    mortality_flag:       bool = False

    # Activated rules (for trace)
    fired_rules: List[str] = field(default_factory=list)

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if k != "fired_rules"}


class LogicEngine:

    # ── NEWS2 Subscoring ─────────────────────────────────────────────────
    def _score_rr(self, rr) -> int:
        if rr <= 8:   return 3
        if rr <= 11:  return 1
        if rr <= 20:  return 0
        if rr <= 24:  return 2
        return 3

    def _score_spo2(self, s) -> int:
        if s <= 91: return 3
        if s <= 93: return 2
        if s <= 95: return 1
        return 0

    def _score_sbp(self, sbp) -> int:
        if sbp <= 90:  return 3
        if sbp <= 100: return 2
        if sbp <= 110: return 1
        if sbp <= 219: return 0
        return 3

    def _score_hr(self, hr) -> int:
        if hr <= 40:  return 3
        if hr <= 50:  return 1
        if hr <= 90:  return 0
        if hr <= 110: return 1
        if hr <= 130: return 2
        return 3

    def _score_temp(self, t) -> int:
        if t <= 35.0: return 3
        if t <= 36.0: return 1
        if t <= 38.0: return 0
        if t <= 39.0: return 1
        return 2

    def _score_gcs(self, g) -> int:
        return 0 if g >= 15 else 3

    # ── SIRS Criteria ─────────────────────────────────────────────────────
    def _sirs(self, v: dict) -> Tuple[bool, bool, bool, bool, int]:
        temp = v["temperature"] > 38.3 or v["temperature"] < 36.0
        hr   = v["heart_rate"] > 90
        rr   = v["respiratory_rate"] > 20
        wbc  = v["wbc"] > 12.0 or v["wbc"] < 4.0
        count = sum([temp, hr, rr, wbc])
        return temp, hr, rr, wbc, count

    # ── Main Inference ────────────────────────────────────────────────────
    def infer(self, facts: PatientFacts) -> RiskResult:
        v = facts.vitals
        r = RiskResult(patient_id=facts.patient_id)

        # NEWS2 subscores
        r.news_rr   = self._score_rr(v["respiratory_rate"])
        r.news_spo2 = self._score_spo2(v["spo2"])
        r.news_sbp  = self._score_sbp(v["systolic_bp"])
        r.news_hr   = self._score_hr(v["heart_rate"])
        r.news_temp = self._score_temp(v["temperature"])
        r.news_gcs  = self._score_gcs(v["gcs_score"])
        r.news_total = r.news_rr + r.news_spo2 + r.news_sbp + r.news_hr + r.news_temp + r.news_gcs

        # SIRS
        st, sh, sr, sw, sc = self._sirs(v)
        r.sirs_temperature, r.sirs_heart_rate = st, sh
        r.sirs_respiratory, r.sirs_wbc        = sr, sw
        r.sirs_count = sc

        # Organ dysfunction
        r.organ_dysfunction    = v["lactate"] > 2.0
        r.acute_kidney_injury  = v["creatinine"] > 1.5
        r.hemodynamic_instability = v["systolic_bp"] < 90 and v["heart_rate"] > 100
        r.respiratory_failure_risk = v["spo2"] < 92 and v["respiratory_rate"] > 25

        # Diagnoses
        infection_evidence = v["wbc"] > 11.0 or v["temperature"] > 38.0
        r.sepsis_suspected  = sc >= 2 and infection_evidence
        r.septic_shock_suspected = (
            r.sepsis_suspected and
            v["map"] < 65 and
            v["lactate"] > 2.0
        )

        # Fired rules
        if r.sirs_temperature: r.fired_rules.append("sirs_temperature(P)")
        if r.sirs_heart_rate:  r.fired_rules.append("sirs_heart_rate(P)")
        if r.sirs_respiratory: r.fired_rules.append("sirs_respiratory(P)")
        if r.sirs_wbc:         r.fired_rules.append("sirs_wbc(P)")
        if r.sepsis_suspected: r.fired_rules.append("sepsis_suspected(P)")
        if r.septic_shock_suspected: r.fired_rules.append("septic_shock_suspected(P)")
        if r.organ_dysfunction: r.fired_rules.append("organ_dysfunction(P)")
        if r.acute_kidney_injury: r.fired_rules.append("acute_kidney_injury(P)")
        if r.hemodynamic_instability: r.fired_rules.append("hemodynamic_instability(P)")
        if r.respiratory_failure_risk: r.fired_rules.append("respiratory_failure_risk(P)")

        # ICU admission criteria
        r.requires_icu = (
            r.septic_shock_suspected or
            r.respiratory_failure_risk or
            v["gcs_score"] < 9 or
            r.hemodynamic_instability
        )
        if r.requires_icu:
            r.fired_rules.append("requires_icu(P)  ← policy rule triggered")

        # Risk classification (backward chain from goals)
        if r.requires_icu or r.septic_shock_suspected or r.news_total >= 7:
            r.risk_level, r.risk_level_int = "Critical", 3
        elif r.sepsis_suspected or r.news_total >= 5:
            r.risk_level, r.risk_level_int = "High", 2
        elif r.organ_dysfunction or r.acute_kidney_injury or r.news_total >= 3:
            r.risk_level, r.risk_level_int = "Medium", 1
        else:
            r.risk_level, r.risk_level_int = "Low", 0

        # Readmission / mortality flags
        r.readmission_risk = r.acute_kidney_injury and v["age"] > 65 or r.sepsis_suspected
        r.mortality_flag   = r.risk_level_int >= 3

        return r

    def explain(self, r: RiskResult) -> str:
        lines = [
            f"=== Inference Trace: {r.patient_id} ===",
            f"",
            f"NEWS2 Subscores:",
            f"  Respiratory Rate  : {r.news_rr}",
            f"  SpO₂              : {r.news_spo2}",
            f"  Systolic BP       : {r.news_sbp}",
            f"  Heart Rate        : {r.news_hr}",
            f"  Temperature       : {r.news_temp}",
            f"  GCS               : {r.news_gcs}",
            f"  TOTAL NEWS2       : {r.news_total}",
            f"",
            f"SIRS Criteria ({r.sirs_count}/4 met):",
            f"  Temperature       : {r.sirs_temperature}",
            f"  Heart Rate        : {r.sirs_heart_rate}",
            f"  Respiratory Rate  : {r.sirs_respiratory}",
            f"  WBC               : {r.sirs_wbc}",
            f"",
            f"Fired Rules:",
        ]
        for rule in r.fired_rules:
            lines.append(f"  ✓ {rule}")
        if not r.fired_rules:
            lines.append("  (no pathological rules fired → normal)")
        lines += [
            f"",
            f"Conclusion:",
            f"  Risk Level        : {r.risk_level}",
            f"  Sepsis Suspected  : {r.sepsis_suspected}",
            f"  Septic Shock      : {r.septic_shock_suspected}",
            f"  ICU Required      : {r.requires_icu}",
            f"  Readmission Risk  : {r.readmission_risk}",
            f"  Mortality Flag    : {r.mortality_flag}",
        ]
        return "\n".join(lines)


NEWS2_BANDS = {
    (0, 0):  ("Routine", "#3fb950"),
    (1, 2):  ("Low-medium", "#79c0ff"),
    (3, 4):  ("Medium — Urgent Review", "#e3b341"),
    (5, 6):  ("High — Emergency Response", "#f0883e"),
    (7, 21): ("Critical — Immediate ICU", "#f85149"),
}


def news2_band(total: int) -> Tuple[str, str]:
    for (lo, hi), (label, color) in NEWS2_BANDS.items():
        if lo <= total <= hi:
            return label, color
    return "Unknown", "#8b949e"
