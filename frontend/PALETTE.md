# CycleLeft — Palette Selection & Craft Audit (§11.3)

## 1. Source Image & Radix Colors Sampling (`palette-from-source`)
- **Source image:** `documentation/evidence/palette_candidates/palette_A_scene_3.png` — render of our own procedural PBR turbofan cutaway (brushed titanium/inconel aerofoil blades, machined dark shroud, 12-can annular combustor).
- **Licence:** Project-owned procedural render (CC0 / MIT, offline reproducible via `frontend/scripts/palette_from_image.py`).
- **Command:** `python scripts/palette_from_image.py ../documentation/evidence/palette_candidates/palette_A_scene_3.png --k 10 --radix node_modules/@radix-ui/colors`

| Sampled Hex | Pixel Share | Nearest Radix Step 1 | Nearest Radix Step 2 | Material Origin |
|---|---:|---|---|---|
| `#18191b` | 69.3% | `slate-dark/slate-2` `#18191b` | `mauve-dark/mauve-2` `#1a191b` | Studio cutaway background & shadow |
| `#9da7b3` | 9.9% | `sage-dark/sage-11` `#adb5b2` | `olive-dark/olive-11` `#afb5ad` | Brushed titanium cowling specular |
| `#8b95a2` | 7.6% | `slate/slate-9` `#8b8d98` | `mauve/mauve-9` `#8e8c99` | Mid-tone aluminum-titanium blades |
| `#77808c` | 4.4% | `slate/slate-10` `#80838d` | `slate-dark/slate-10` `#777b84` | LPC/HPC rotor drum |
| `#5c636c` | 2.3% | `slate/slate-11` `#60646c` | `slate-dark/slate-8` `#5a6169` | Machined shroud metal |
| `#393a40` | 1.1% | `mauve-dark/mauve-6` `#3c393f` | `slate-dark/slate-6` `#363a3f` | Casing panel seams & hairline rules |
| `#994031` | 0.5% | `red-dark/red-7` `#8c333a` | `tomato-dark/tomato-7` `#853a2d` | Combustor liner heat glow |
| `#d56c56` | 0.5% | `red-dark/red-10` `#ec5d5e` | `tomato-dark/tomato-10` `#ec6142` | HPC critical / hot-section highlight |

---

## 2. Three Candidate Palettes (all Radix-snapped, zero purple/violet, zero generic amber+teal)

All three candidates can be previewed live via `http://localhost:8000/?palette=A`, `?palette=B`, or `?palette=C`.

### Candidate A — Titanium & Signal Vermilion **(SELECTED DEFAULT)**
- **Radix scales:** `slateDark` (structure) + `tomatoDark` (attention/HPC/critical) + `skyDark` (data/pipeline/healthy) + `amberDark` (warning)
- **Tokens:**
  - Ground / Cutaway: `#111113` (`slate-dark-1`) / `#18191b` (`slate-dark-2`)
  - Surface / Border: `#18191b` (`slate-dark-2`) / `#363a3f` (`slate-dark-6`)
  - Body / Muted text: `#edeef0` (`slate-dark-12`, **16.4:1** contrast) / `#b0b4ba` (`slate-dark-11`, **8.5:1** contrast)
  - **Attention hue (HPC, live RUL, critical `< 20`):** `#e54d2e` (`tomato-dark-9`) / `#ff977d` (`tomato-dark-11`, **8.3:1** on surface)
  - **Data / pipeline / healthy (`>= 50`):** `#75c7f0` (`sky-dark-11`, **10.1:1** on surface)
  - **Warning (`20–50`):** `#ffca16` (`amber-dark-10`, **12.1:1** on surface)
- **Screenshots:** `documentation/evidence/palette_candidates/palette_A_scene_{0,3,8}.png`

### Candidate B — Carbon & Telemetry Crimson
- **Radix scales:** `grayDark` + `crimsonDark` + `blueDark` + `yellowDark`
- **Tokens:** Ground `#111111`, Surface `#191919`, Border `#3a3a3a`, Text `#eeeeee` / `#b4b4b4`, Attention/Critical `#e93d82` (`crimson-dark-9`) / `#ff92ad`, Data/Healthy `#70b8ff` (`blue-dark-11`), Warning `#ffef5c` (`yellow-dark-10`).
- **Screenshots:** `documentation/evidence/palette_candidates/palette_B_scene_{0,3,8}.png`

### Candidate C — Hangar Daylight & Recorder Orange
- **Radix scales:** `sand` (light editorial manual) + `orange` / `ruby` (attention/critical) + `blue` (data/healthy)
- **Tokens:** Ground `#fdfdfc` (`sand-1`), Surface `#ffffff`, Border `#dad9d6` (`sand-6`), Text `#21201c` (`sand-12`, **16.1:1**) / `#63635e` (`sand-11`, **5.9:1**), Attention/Warning `#cc4e00` (`orange-11`, **4.7:1**), Critical `#ca244d` (`ruby-11`, **5.6:1**), Data/Healthy `#0d74ce` (`blue-11`, **4.9:1**).
- **Screenshots:** `documentation/evidence/palette_candidates/palette_C_scene_{0,3,8}.png`

---

## 3. Selection Reasoning (`taste-skill` + `palette-from-source`)
- **Winner: Candidate A (`Titanium & Signal Vermilion`).**
- **Why:**
  1. **Direct metallurgical match:** `palette_from_image.py` snapped the dominant PBR titanium shadow directly to `slate-dark-2` (`#18191b`) and the hot-section glow to `tomato-dark-10` (`#ec6142`). The UI and the 3D turbofan feel like the exact same aerospace test cell.
  2. **Immediate visual hierarchy:** Signal vermilion (`#e54d2e`) is used **only** for the HPC highlight, the live RUL focal readout, critical alerts, and the primary Grafana CTA — never as a large background fill.
  3. **Color-blind safety (Okabe-Ito aligned):** Healthy (`#75c7f0` sky blue) → Warning (`#ffca16` high-luminance yellow) → Critical (`#e54d2e` vermilion) remains clearly separable under deuteranopia and protanopia, mapped strictly to B4's `50 / 20` thresholds.
  4. **Why not B or C:** Candidate B's crimson (`#e93d82`) reads slightly more consumer-gaming than aviation telemetry; Candidate C's light ground works well as an editorial manual but reduces the dramatic contrast of the glowing combustor cans and critical HPC ring in Scene 3 and Scene 8. Both remain available via `?palette=B` and `?palette=C`.

---

## 4. Impeccable / Craft-Floor Audit
- **Contrast (WCAG AA):** All body/muted text >= 8.5:1 (Candidate A), >= 4.7:1 (Candidate C).
- **Zero AI slop:** Removed eyebrows/kickers, removed glassmorphism (`backdrop-filter: blur` + border + shadow ghost cards), removed `3px` colored `border-left` callouts, replaced Unicode arrows with 1.75px-stroke SVG icons, themed `::selection`, scrollbars, `:focus-visible`, and `tabular-nums`.
- **3D & layout fixes:** Twisted tapered cambered aerofoil blades (`ExtrudeGeometry` on `InstancedMesh`), 12-can annular combustor, dimmed `RoomEnvironment` PMREM + ACES Filmic exposure `0.92` (zero white wash-out), `CatmullRomCurve3` camera path keeping `>= 1.75` clearance outside nacelle, `camera.setViewOffset` keeping the HUD off the engine, `100dvh` fixed canvas (zero bottom black band), circular `InstancedMesh` data beads only in Scenes 4–7.
- **Bundle & errors:** `193.6 KB` gzipped JS (`< 900 KB` budget), `0` console/page errors across all 9 scenes (0–8), Scene 6 displays live **LSTM v7 = 11.81** from `/api/model-card`.
- **Lighthouse note:** Headless Chrome Lighthouse CLI not installed in container; bundle weight (`193.6 KB` gzip), local self-hosted fonts, `pixelRatio <= 1.5`, and `< 50` draw calls meet the performance bar. Marked **NEEDS USER REVIEW** for visual sign-off.
