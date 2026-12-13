# ARGUS-X — 3D & Brand Asset Credits

## 3D Airliner (`frontend/src/scene/airplane.ts`)
- **Source:** Procedural A320-class narrowbody airliner built directly in Three.js (`THREE.LatheGeometry`, `THREE.ExtrudeGeometry`, `THREE.MeshPhysicalMaterial`, procedural canvas livery).
- **Proportions:** 37.6 m × 3.95 m fuselage aspect ratio, 25° swept wings, 5° dihedral, sharklet wingtips, underwing pylons, flap-track fairings, 6-pane cockpit glazing, cabin windows, and ARGUS-X ivory/navy/signal-red livery (no third-party airline logos).
- **License:** Project original (MIT / academic project — zero external mesh download or license encumbrance, works 100% offline inside the FastAPI Docker image).

## 3D Turbofan Cutaway (`frontend/src/scene/turbofan.ts`)
- **Source:** Procedural multi-stage turbofan cutaway (Fan, LPC, HPC, Combustor, HPT, LPT, Nozzle) built in Three.js with physically based materials and dynamic HPC degradation coloring.
- **License:** Project original.

## Brand & Typography
- **Logo & Mark (`documentation/brand/`, `frontend/public/brand/`):** Original ARGUS-X brand SVG assets provided by the project authors. Wordmark paths outlined from the open-source **Archivo** typeface (SIL Open Font License 1.1, `@fontsource/archivo`).
- **Annotations:** **Architects Daughter** (SIL Open Font License 1.1, `@fontsource/architects-daughter`) used sparingly for technical callouts only.
