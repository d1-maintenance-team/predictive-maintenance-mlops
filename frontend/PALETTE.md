# ARGUS-X — Palette & Accessibility Specification (§12.2)

## Active Default Palette (User Brand Palette)

Selected directly from the ARGUS-X brand system (`documentation/brand/`). The background uses a soft three-stop daylight gradient `#FFE3D6 → #FFF7F2 → #EEF0F6`.

| Role | Token | Hex | Contrast vs `#FFF7F2` (Ivory) | WCAG Level |
| :--- | :--- | :--- | :--- | :--- |
| Primary Canvas | `--bg` | `#FFF7F2` | 1.00 : 1 | — |
| Warm Surface / Tint | `--bg-cutaway` | `#FFE3D6` | 1.15 : 1 | Surface |
| Blush Accent / Band | `--blush` | `#FFC6B8` | 1.44 : 1 | Accent / Fill |
| Signal Red (Critical / RUL) | `--attention` | `#E3515B` | 3.68 : 1 (UI / Large) | AA Large / UI |
| Deep Burgundy (Accent Text) | `--attention-text` | `#8B2E3D` | 7.64 : 1 | AAA |
| Aerospace Navy (Body & UI Ink) | `--text` | `#2F4A72` | 8.39 : 1 | AAA |
| Secondary Muted Ink | `--muted` | `#5A4B5A` | 7.79 : 1 | AAA |

### Safety & Color-Blindness Rules
- Status indicators (`● SAIN`, `▲ MAINTENANCE`, `■ CRITIQUE`) pair distinct geometric icons and text labels with color so status never relies on color alone.
- Signal Red (`#E3515B`) is used for large numerals, graphical marks, and solid badges with `#FFF7F2` text (`3.68:1`), while smaller inline red text uses Deep Burgundy (`#8B2E3D`, `7.64:1` AAA).

## Alternate Palettes (Query String Switcher)
The three earlier studio palettes remain accessible via URL query parameters for comparison:
- `?palette=A` — Aerospace Slate & Aviation Signal (Dark)
- `?palette=B` — Editorial Light Blueprint & Signal Crimson (Light)
- `?palette=C` — Night Cockpit Sapphire & Coral Telemetry (Dark)
