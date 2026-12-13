# ARGUS-X — Frontend & Grafana Impeccable Visual Audit (§13.2 + §13.5 + §14)

**Audit date:** 2026-12-13  
**Runtime console errors:** `0` across all loader states (`?still=15, 64, 100`) and all 9 scroll scenes (`scene-0` .. `scene-8`).

## 1. Anti-Slop & Craft Checklist (Skills Applied)
- **Palette (`#FFF7F2`, `#FFE3D6`, `#FFC6B8`, `#E3515B`, `#8B2E3D`, `#2F4A72`):** Applied consistently across loader, sky gradient, 3D airliner livery, SVG diagrams, and live telemetry. Zero generic dark+amber/teal, zero purple gradients, zero glassmorphism blur cards.
- **No repeated card template:** Every scene uses a distinct editorial layout:
  - Scene 0: Borderless editorial hero directly over soft ivory atmospheric scrim.
  - Scene 1: Right-aligned pull-quote with vertical burgundy rule.
  - Scene 2: Bottom-left axial cutaway caption strip + max 3 crisp navy-on-ivory leader-line labels (`Fan`, `HPC`, `Turbines`).
  - Scene 3: Left-aligned hairline specification ledger with crimson HPC focus.
  - Scene 4: Monumental `14/21` typographic spread.
  - Scene 5: Animated SVG Pipeline Architecture diagram (8 live nodes + MLflow + Evidently feedback loop).
  - Scene 6: SVG Model Comparison chart (`XGBoost 5-fold`, `LSTM v7 (GPU)`, `Li et al. 2018`, `Zheng et al. 2017`; `lstm_v6` excluded).
  - Scene 7: SVG Drift → Retraining diagram hydrated live from `/api/drift`.
  - Scene 8: Live telemetry band with monumental RUL, dedicated confidence-interval line, non-color-only status chip (`● SAIN` / `▲ MAINTENANCE` / `■ CRITIQUE`), and live SVG RUL curve with shaded 20/50 bands.
- **Loader (`§14.2`):** Ported from `documentation/brand/loader-preview.html` driven by real readiness (`document.fonts.ready` + Three.js first frame + first `/api/fleet` with 3s timeout), `Entrer ↵` / keyboard skip, `sessionStorage` repeat-visit short mode, and `prefers-reduced-motion`.

## 2. Visual QA Findings & Fixes Applied
| Area | Defect Found in Pass 1 | Fix Applied in Pass 2 | Status |
| :--- | :--- | :--- | :--- |
| Grafana G1–G6 | Narrow 4-col stat titles truncated (`Moteurs sur...`); top banner clipped 3rd line (`/alerts`); `Alertes actives` squeezed into 4 cols; `action` clipped in `critical-engines`. | Shortened stat titles (`Flotte`, `Critiques`, `RUL min`, `Dérive`, `RMSE direct`), expanded banner `h=4`, moved `Alertes actives` to `w=8, h=9` beside Maintenance Queue, shortened `action` to `Inspecter`. | FIXED |
| Scene 0 Hero | Headline overlapped dark navy fuselage stripe. | Added soft borderless radial ivory scrim behind `.editorial-hero` and shifted Scene 0 look-target to frame airliner cleanly to the right. | FIXED |
| Airliner UV | Upside-down `ARGUS-X` canvas text on fuselage flank. | Removed mirrored UV text; kept clean Ivory/Navy/Signal-Red livery + compact porthole windows. | FIXED |
| Scene 2 Cutaway | Nacelle cutaway still closed at Scene 2 scroll offset. | Shifted cutaway ramp `seg(p, 0.13, 0.22)` so nacelle is fully cut open by Scene 2. | FIXED |
| Scene 4 Labels | Scene 3 leader-line labels lingered mid-fade into Scene 4. | Tightened label fade-out window to `seg(p, 0.37, 0.41)`. | FIXED |
| Scene 5 SVG | Red connector between `Evidently` and `MLflow 3.18` terminated early. | Connected `M729 102 V168 H652` and `M520 168 H344` cleanly between both nodes. | FIXED |
| Scene 8 KPI | `8.5 (8–9)` wrapped mid-parenthesis. | Separated `8.5` (`.rul-number`) and `cycles restants · IC 8–9` (`.rul-unit`). | FIXED |
