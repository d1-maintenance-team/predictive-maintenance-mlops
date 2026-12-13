export type PaletteId = "A" | "B" | "C";

export interface CyclePalette {
  id: PaletteId;
  name: string;
  mode: "dark" | "light";
  // CSS tokens (all snapped to @radix-ui/colors steps)
  bg: string;
  bgCutaway: string;
  surface: string;
  surfaceAlt: string;
  border: string;
  text: string;
  muted: string;
  attention: string;     // HPC, live RUL focal point, critical accent
  attentionText: string; // High-contrast text/badge variant
  data: string;          // Pipeline / sensor stream / healthy cool hue
  warning: string;       // Warning RUL (20-50) — color-blind distinguishable
  critical: string;      // Critical RUL (<20)
  // Three.js hex equivalents
  sceneBgHex: number;
  sceneCutawayHex: number;
  healthyHex: number;
  warningHex: number;
  criticalHex: number;
  dataHex: number;
  driftHex: number;
  exposure: number;
}

export const PALETTES: Record<PaletteId, CyclePalette> = {
  // Candidate A: Titanium Slate + Aviation Signal Vermilion + Flight Sky (Radix slateDark / tomatoDark / skyDark / amberDark)
  A: {
    id: "A",
    name: "Titanium & Signal Vermilion",
    mode: "dark",
    bg: "#111113",           // slate-dark-1
    bgCutaway: "#18191b",    // slate-dark-2
    surface: "#18191b",      // slate-dark-2
    surfaceAlt: "#212225",   // slate-dark-3
    border: "#363a3f",       // slate-dark-6
    text: "#edeef0",         // slate-dark-12 (16.4:1 on #111113)
    muted: "#b0b4ba",        // slate-dark-11 (8.5:1 on #111113)
    attention: "#e54d2e",    // tomato-dark-9
    attentionText: "#ff977d",// tomato-dark-11 (8.3:1 on #18191b)
    data: "#75c7f0",         // sky-dark-11 (10.1:1 on #18191b)
    warning: "#ffca16",      // amber-dark-10 (12.1:1 on #18191b)
    critical: "#e54d2e",     // tomato-dark-9
    sceneBgHex: 0x111113,
    sceneCutawayHex: 0x18191b,
    healthyHex: 0x75c7f0,
    warningHex: 0xffca16,
    criticalHex: 0xe54d2e,
    dataHex: 0x75c7f0,
    driftHex: 0xe54d2e,
    exposure: 0.92,
  },
  // Candidate B: Carbon Graphite + Telemetry Crimson + Cobalt (Radix grayDark / crimsonDark / blueDark / yellowDark)
  B: {
    id: "B",
    name: "Carbon & Telemetry Crimson",
    mode: "dark",
    bg: "#111111",           // gray-dark-1
    bgCutaway: "#191919",    // gray-dark-2
    surface: "#191919",      // gray-dark-2
    surfaceAlt: "#222222",   // gray-dark-3
    border: "#3a3a3a",       // gray-dark-6
    text: "#eeeeee",         // gray-dark-12
    muted: "#b4b4b4",        // gray-dark-11
    attention: "#e93d82",    // crimson-dark-9
    attentionText: "#ff92ad",// crimson-dark-11
    data: "#70b8ff",         // blue-dark-11
    warning: "#ffef5c",      // yellow-dark-10
    critical: "#e93d82",     // crimson-dark-9
    sceneBgHex: 0x111111,
    sceneCutawayHex: 0x191919,
    healthyHex: 0x70b8ff,
    warningHex: 0xffef5c,
    criticalHex: 0xe93d82,
    dataHex: 0x70b8ff,
    driftHex: 0xe93d82,
    exposure: 0.92,
  },
  // Candidate C: Hangar Daylight + Flight-Recorder Orange + Blueprint Blue (Radix sand / orange / blue / ruby)
  C: {
    id: "C",
    name: "Hangar Daylight & Recorder Orange",
    mode: "light",
    bg: "#fdfdfc",           // sand-1
    bgCutaway: "#f1f0ef",    // sand-3
    surface: "#ffffff",      // white
    surfaceAlt: "#f9f9f8",   // sand-2
    border: "#dad9d6",       // sand-6
    text: "#21201c",         // sand-12 (16.1:1 on #fdfdfc)
    muted: "#63635e",        // sand-11 (5.9:1 on #fdfdfc)
    attention: "#cc4e00",    // orange-11 (4.7:1 on #ffffff)
    attentionText: "#cc4e00",// orange-11
    data: "#0d74ce",         // blue-11 (4.9:1 on #ffffff)
    warning: "#cc4e00",      // orange-11
    critical: "#ca244d",     // ruby-11 (5.6:1 on #ffffff)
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

export function resolvePalette(): CyclePalette {
  const param = new URLSearchParams(window.location.search).get("palette")?.toUpperCase();
  if (param === "A" || param === "B" || param === "C") return PALETTES[param];
  return PALETTES.A;
}

export function applyPaletteTokens(p: CyclePalette): void {
  const root = document.documentElement;
  root.dataset.theme = p.mode;
  root.dataset.palette = p.id;
  root.style.setProperty("--bg", p.bg);
  root.style.setProperty("--bg-cutaway", p.bgCutaway);
  root.style.setProperty("--surface", p.surface);
  root.style.setProperty("--surface-alt", p.surfaceAlt);
  root.style.setProperty("--border", p.border);
  root.style.setProperty("--text", p.text);
  root.style.setProperty("--muted", p.muted);
  root.style.setProperty("--attention", p.attention);
  root.style.setProperty("--attention-text", p.attentionText);
  root.style.setProperty("--data", p.data);
  root.style.setProperty("--warning", p.warning);
  root.style.setProperty("--critical", p.critical);
}
