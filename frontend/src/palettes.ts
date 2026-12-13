export type PaletteId = "USER" | "A" | "B" | "C";

export interface ArgusPalette {
  id: PaletteId;
  name: string;
  mode: "light" | "dark";
  bg: string;
  bgGradient: string;
  surface: string;
  surfaceAlt: string;
  border: string;
  text: string;
  heading: string;
  muted: string;
  attention: string;     // Signal red: HPC, live RUL >= 24px, critical (<20), CTA
  warning: string;       // Burgundy: warning (20-50), small red-family text (AA-safe)
  healthy: string;       // Navy: body text, data/pipeline lines, healthy (>=50)
  // Three.js hex
  sceneBgHex: number;
  sceneCutawayHex: number;
  healthyHex: number;
  warningHex: number;
  criticalHex: number;
  dataHex: number;
  driftHex: number;
  exposure: number;
}

export const PALETTES: Record<PaletteId, ArgusPalette> = {
  // User's mandatory default palette (§12.2)
  USER: {
    id: "USER",
    name: "ARGUS-X Ivory, Peach & Navy (User Default)",
    mode: "light",
    bg: "#FFF7F2",
    bgGradient: "linear-gradient(180deg, #FFE3D6 0%, #FFF7F2 55%, #EEF0F6 100%)",
    surface: "#FFE3D6",
    surfaceAlt: "#FFF7F2",
    border: "#FFC6B8",
    text: "#2F4A72",       // Navy on Ivory = 8.3:1 (AAA)
    heading: "#8B2E3D",    // Burgundy on Ivory = 7.1:1 (AAA)
    muted: "#4C6285",      // Tinted navy on Ivory = 5.6:1 (AA)
    attention: "#E3515B",  // Signal red (large text >= 24px, icons, 3D HPC, critical)
    warning: "#8B2E3D",    // Burgundy (AA-safe small text & warning 20-50)
    healthy: "#2F4A72",    // Navy (healthy >= 50 & data/pipeline)
    sceneBgHex: 0xfef4ee,
    sceneCutawayHex: 0xf7eee9,
    healthyHex: 0x2f4a72,
    warningHex: 0x8b2e3d,
    criticalHex: 0xe3515b,
    dataHex: 0x2f4a72,
    driftHex: 0xe3515b,
    exposure: 0.90,
  },
  // Optional alternates from §11.3
  A: {
    id: "A",
    name: "Titanium & Signal Vermilion (Alternate)",
    mode: "dark",
    bg: "#111113",
    bgGradient: "#111113",
    surface: "#18191b",
    surfaceAlt: "#212225",
    border: "#363a3f",
    text: "#edeef0",
    heading: "#ff977d",
    muted: "#b0b4ba",
    attention: "#e54d2e",
    warning: "#ffca16",
    healthy: "#75c7f0",
    sceneBgHex: 0x111113,
    sceneCutawayHex: 0x18191b,
    healthyHex: 0x75c7f0,
    warningHex: 0xffca16,
    criticalHex: 0xe54d2e,
    dataHex: 0x75c7f0,
    driftHex: 0xe54d2e,
    exposure: 0.92,
  },
  B: {
    id: "B",
    name: "Carbon & Telemetry Crimson (Alternate)",
    mode: "dark",
    bg: "#111111",
    bgGradient: "#111111",
    surface: "#191919",
    surfaceAlt: "#222222",
    border: "#3a3a3a",
    text: "#eeeeee",
    heading: "#ff92ad",
    muted: "#b4b4b4",
    attention: "#e93d82",
    warning: "#ffef5c",
    healthy: "#70b8ff",
    sceneBgHex: 0x111111,
    sceneCutawayHex: 0x191919,
    healthyHex: 0x70b8ff,
    warningHex: 0xffef5c,
    criticalHex: 0xe93d82,
    dataHex: 0x70b8ff,
    driftHex: 0xe93d82,
    exposure: 0.92,
  },
  C: {
    id: "C",
    name: "Hangar Daylight & Recorder Orange (Alternate)",
    mode: "light",
    bg: "#fdfdfc",
    bgGradient: "#fdfdfc",
    surface: "#ffffff",
    surfaceAlt: "#f9f9f8",
    border: "#dad9d6",
    text: "#21201c",
    heading: "#cc4e00",
    muted: "#63635e",
    attention: "#cc4e00",
    warning: "#cc4e00",
    healthy: "#0d74ce",
    sceneBgHex: 0xebeae6,
    sceneCutawayHex: 0xe2e1dc,
    healthyHex: 0x0090ff,
    warningHex: 0xf76b15,
    criticalHex: 0xe54666,
    dataHex: 0x0d74ce,
    driftHex: 0xf76b15,
    exposure: 0.88,
  },
};

export function resolvePalette(): ArgusPalette {
  const param = new URLSearchParams(window.location.search).get("palette")?.toUpperCase();
  if (param === "A" || param === "B" || param === "C") return PALETTES[param];
  return PALETTES.USER;
}

export function applyPaletteTokens(p: ArgusPalette): void {
  const root = document.documentElement;
  root.dataset.theme = p.mode;
  root.dataset.palette = p.id;
  root.style.setProperty("--bg", p.bg);
  root.style.setProperty("--bg-gradient", p.bgGradient);
  root.style.setProperty("--surface", p.surface);
  root.style.setProperty("--surface-alt", p.surfaceAlt);
  root.style.setProperty("--border", p.border);
  root.style.setProperty("--text", p.text);
  root.style.setProperty("--heading", p.heading);
  root.style.setProperty("--muted", p.muted);
  root.style.setProperty("--attention", p.attention);
  root.style.setProperty("--warning", p.warning);
  root.style.setProperty("--healthy", p.healthy);
}
