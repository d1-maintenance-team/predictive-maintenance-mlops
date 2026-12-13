# ARGUS-X — 3D & Brand Asset Credits

## 3D Airliner (`frontend/public/models/a320.glb`)
- **Model:** Airbus A320 (logo-free variant `A320_nologo.glb`, 250 KB GLB)
- **Author / Source:** AMVLab — `amvlab/aircraft-models` ([GitHub repository](https://github.com/amvlab/aircraft-models))
- **License:** **Creative Commons Attribution 4.0 International (CC BY 4.0)** — https://creativecommons.org/licenses/by/4.0/
- **Modifications made:** Self-hosted as `/models/a320.glb` (zero airline logos, zero Airbus branding), scaled and oriented to scene axes, finished in ARGUS-X warm-ivory physical clearcoat (`#FFF7F2`), and clipped/aligned seamlessly with the procedural turbofan cutaway.
- **Additional sources checked during §15.6 search:**
  - `https://github.com/amvlab/aircraft-models` (CC BY 4.0, logo-free `A320_nologo.glb`, 250 KB — **selected**)
  - `https://github.com/Ysurac/FlightAirMap-3dmodels` (Cesium tracking GLB — no explicit CC0/CC-BY root license file, skipped)
  - `https://poly.pizza` (low-poly generic airplanes only, no realistic A320, skipped)
  - `https://sketchfab.com` (`A320neo` CC-BY requires interactive login for GLB export, skipped in favor of direct CC BY 4.0 repo)

## 3D Turbofan Cutaway (`frontend/src/scene/turbofan.ts`)
- **Source:** Procedural multi-stage turbofan cutaway (Fan, LPC, HPC, Combustor, HPT, LPT, Nozzle) built in Three.js with physically based materials and dynamic HPC degradation coloring.
- **License:** Project original.

## Brand & Typography
- **Logo & Mark (`documentation/brand/`, `frontend/public/brand/`):** Original ARGUS-X brand SVG assets provided by the project authors. Wordmark paths outlined from the open-source **Archivo** typeface (SIL Open Font License 1.1, `@fontsource/archivo`).
- **Annotations:** **Architects Daughter** (SIL Open Font License 1.1, `@fontsource/architects-daughter`) used sparingly for technical callouts.
