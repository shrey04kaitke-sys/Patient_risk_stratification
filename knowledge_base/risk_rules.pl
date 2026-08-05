% ============================================================
% risk_rules.pl — Patient Risk Stratification Knowledge Base
% NEWS2-based clinical scoring system in FOL
% ============================================================

% ---- NEWS2 Scoring Rules ------------------------------------
% National Early Warning Score 2 (Royal College of Physicians)

% Respiratory Rate scoring
news_rr(P, 3) :- vital(P, respiratory_rate, V), V =< 8.
news_rr(P, 1) :- vital(P, respiratory_rate, V), V >= 9, V =< 11.
news_rr(P, 0) :- vital(P, respiratory_rate, V), V >= 12, V =< 20.
news_rr(P, 2) :- vital(P, respiratory_rate, V), V >= 21, V =< 24.
news_rr(P, 3) :- vital(P, respiratory_rate, V), V >= 25.

% SpO2 scoring
news_spo2(P, 3) :- vital(P, spo2, V), V =< 91.
news_spo2(P, 2) :- vital(P, spo2, V), V >= 92, V =< 93.
news_spo2(P, 1) :- vital(P, spo2, V), V >= 94, V =< 95.
news_spo2(P, 0) :- vital(P, spo2, V), V >= 96.

% Systolic BP scoring
news_sbp(P, 3) :- vital(P, systolic_bp, V), V =< 90.
news_sbp(P, 2) :- vital(P, systolic_bp, V), V >= 91, V =< 100.
news_sbp(P, 1) :- vital(P, systolic_bp, V), V >= 101, V =< 110.
news_sbp(P, 0) :- vital(P, systolic_bp, V), V >= 111, V =< 219.
news_sbp(P, 3) :- vital(P, systolic_bp, V), V >= 220.

% Heart Rate scoring
news_hr(P, 3) :- vital(P, heart_rate, V), V =< 40.
news_hr(P, 1) :- vital(P, heart_rate, V), V >= 41, V =< 50.
news_hr(P, 0) :- vital(P, heart_rate, V), V >= 51, V =< 90.
news_hr(P, 1) :- vital(P, heart_rate, V), V >= 91, V =< 110.
news_hr(P, 2) :- vital(P, heart_rate, V), V >= 111, V =< 130.
news_hr(P, 3) :- vital(P, heart_rate, V), V >= 131.

% Temperature scoring
news_temp(P, 3) :- vital(P, temperature, V), V =< 35.0.
news_temp(P, 1) :- vital(P, temperature, V), V > 35.0, V =< 36.0.
news_temp(P, 0) :- vital(P, temperature, V), V > 36.0, V =< 38.0.
news_temp(P, 1) :- vital(P, temperature, V), V > 38.0, V =< 39.0.
news_temp(P, 2) :- vital(P, temperature, V), V > 39.0.

% GCS scoring
news_gcs(P, 3) :- vital(P, gcs_score, V), V < 15.
news_gcs(P, 0) :- vital(P, gcs_score, V), V >= 15.

% ---- Lab-based Sepsis Indicators ----------------------------

% SIRS Criteria (basis of sepsis definition)
sirs_temperature(P) :-
    ( vital(P, temperature, V), V > 38.3 ;
      vital(P, temperature, V), V < 36.0 ).

sirs_heart_rate(P) :-
    vital(P, heart_rate, V), V > 90.

sirs_respiratory(P) :-
    vital(P, respiratory_rate, V), V > 20.

sirs_wbc(P) :-
    ( vital(P, wbc, V), V > 12.0 ;
      vital(P, wbc, V), V < 4.0 ).

% SIRS count
sirs_criteria_met(P, N) :-
    (sirs_temperature(P) -> T = 1 ; T = 0),
    (sirs_heart_rate(P)  -> H = 1 ; H = 0),
    (sirs_respiratory(P) -> R = 1 ; R = 0),
    (sirs_wbc(P)         -> W = 1 ; W = 0),
    N is T + H + R + W.

% Lactate-based organ dysfunction
organ_dysfunction(P) :-
    vital(P, lactate, V), V > 2.0.

acute_kidney_injury(P) :-
    vital(P, creatinine, V), V > 1.5.

% ---- High-level Diagnoses ------------------------------------

% Sepsis: ≥2 SIRS criteria + infection evidence
sepsis_suspected(P) :-
    sirs_criteria_met(P, N), N >= 2,
    ( vital(P, wbc, W), W > 11.0 ;
      vital(P, temperature, T), T > 38.0 ).

% Septic Shock: sepsis + MAP < 65 + lactate > 2
septic_shock_suspected(P) :-
    sepsis_suspected(P),
    vital(P, map, M), M < 65,
    vital(P, lactate, L), L > 2.0.

% Hemodynamic instability
hemodynamic_instability(P) :-
    vital(P, systolic_bp, SBP), SBP < 90,
    vital(P, heart_rate, HR), HR > 100.

% Respiratory failure risk
respiratory_failure_risk(P) :-
    vital(P, spo2, S), S < 92,
    vital(P, respiratory_rate, RR), RR > 25.

% ---- ICU Admission Criteria (FOL policy rule) ---------------
% "Any patient with septic shock OR respiratory failure risk OR GCS<9 requires ICU"
requires_icu(P) :-
    ( septic_shock_suspected(P) ;
      respiratory_failure_risk(P) ;
      ( vital(P, gcs_score, G), G < 9 ) ;
      hemodynamic_instability(P) ).

% ---- Risk Level Classification ------------------------------

risk_critical(P) :-
    requires_icu(P).

risk_high(P) :-
    sepsis_suspected(P),
    \+ risk_critical(P).

risk_medium(P) :-
    ( organ_dysfunction(P) ; acute_kidney_injury(P) ),
    \+ risk_high(P),
    \+ risk_critical(P).

risk_low(P) :-
    \+ sepsis_suspected(P),
    \+ organ_dysfunction(P),
    \+ hemodynamic_instability(P).

% ---- Readmission Risk Rule ----------------------------------
% "Patients with AKI AND age > 65 have elevated readmission risk"
high_readmission_risk(P) :-
    acute_kidney_injury(P),
    vital(P, age, A), A > 65.

high_readmission_risk(P) :-
    sepsis_suspected(P).
