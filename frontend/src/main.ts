import "./style.css";
import * as THREE from "three";
import { RGBELoader } from "three/examples/jsm/loaders/RGBELoader.js";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import Lenis from "lenis";

import thresholdsConfig from "../../config/thresholds.json";
import { PROJECT_NAME, PROJECT_SLOGAN, TEAM_LINE } from "./brand";
import { applyLanguage, Lang, TRANSLATIONS } from "./i18n";
import { applyPaletteTokens, ArgusPalette, resolvePalette } from "./palettes";
import { initLoader } from "./loader";
import {
  renderDriftDiagram,
  renderModelChart,
  renderPipelineDiagram,
} from "./diagrams";
import { buildAirplane } from "./scene/airplane";
import { buildCloudSky } from "./scene/clouds";
import { buildTurbofan, TurbofanRig } from "./scene/turbofan";
import { buildTelemetryFlow } from "./scene/particles";

gsap.registerPlugin(ScrollTrigger);

interface FleetRow {
  engine_id: number;
  cycle: number;
  predicted_rul: number;
  rul_low?: number | null;
  rul_high?: number | null;
  status: string;
  uncertainty_flag?: string;
  recommended_action?: string;
}

const activePalette: ArgusPalette = resolvePalette();
applyPaletteTokens(activePalette);

// Enforce single brand constant on DOM
document.title = `${PROJECT_NAME} — ${PROJECT_SLOGAN}`;
const navBrand = document.getElementById("brand-name-nav");
if (navBrand) navBrand.textContent = PROJECT_NAME;
const navSlogan = document.getElementById("brand-slogan-nav");
if (navSlogan) navSlogan.textContent = PROJECT_SLOGAN;
const footerTeam = document.getElementById("brand-footer-team");
if (footerTeam) footerTeam.textContent = TEAM_LINE;

const loader = initLoader();

let currentLang: Lang = "fr";
let selectedEngineId = 31;
let grafanaPort = 3000;
let thresholds = {
  critical: Number(thresholdsConfig.critical ?? 20),
  warning: Number(thresholdsConfig.warning ?? 50),
  rul_cap: Number(thresholdsConfig.rul_cap ?? 130),
};
let fleetMap = new Map<number, FleetRow>();
let turbofanRig: TurbofanRig | null = null;
let lastDrift: { dataset_drift?: number | boolean; n_drifted?: number; drift_share?: number; promoted?: number } | null = null;
let lastModels: Array<{ key: string; label: string; rmse: number }> = [
  { key: "xgboost", label: "XGBoost (5-fold)", rmse: 10.79 },
  { key: "lstm_v7", label: "LSTM v7 (GPU)", rmse: 11.81 },
  { key: "published_li_2018", label: "Li et al. 2018 (CNN)", rmse: 12.61 },
  { key: "published_zheng_2017", label: "Zheng et al. 2017 (LSTM)", rmse: 16.14 },
];

// Initial diagrams render immediately so zero blank boxes exist even before API responds
function renderAllDiagrams(): void {
  const pipeSlot = document.getElementById("pipeline-diagram");
  if (pipeSlot) renderPipelineDiagram(pipeSlot, currentLang);
  const modelSlot = document.getElementById("model-chart");
  if (modelSlot) renderModelChart(modelSlot, lastModels, currentLang);
  const driftSlot = document.getElementById("drift-diagram");
  if (driftSlot) renderDriftDiagram(driftSlot, lastDrift, currentLang);
}

function rulHex(rul: number | null): number {
  if (rul === null) return activePalette.healthyHex;
  if (rul < thresholds.critical) return activePalette.criticalHex;
  if (rul < thresholds.warning) return activePalette.warningHex;
  return activePalette.healthyHex;
}

function selectEngine(eid: number): void {
  selectedEngineId = eid;
  const sel = document.getElementById("engine-select") as HTMLSelectElement | null;
  if (sel) sel.value = String(eid);
  updateHpcFromSelection();
  void loadEngineHistory(eid);
}

function statusKey(st: string): "critical" | "warning" | "normal" {
  const u = st.toUpperCase();
  return u === "CRITICAL" ? "critical" : u === "WARNING" ? "warning" : "normal";
}

/** 10 x 10 map of the whole fleet: one cell per engine, coloured by status, click to select. */
function renderFleetMap(): void {
  const host = document.getElementById("fleet-map");
  const counts = document.getElementById("cr-counts");
  const dict = TRANSLATIONS[currentLang];
  const rows = Array.from(fleetMap.values()).sort((a, b) => a.engine_id - b.engine_id);
  if (counts) {
    const n = { normal: 0, warning: 0, critical: 0 };
    rows.forEach((r) => (n[statusKey(r.status)] += 1));
    counts.innerHTML = rows.length
      ? `<span class="cnt cnt--normal"><b>${n.normal}</b>${dict.cntGood}</span><span class="cnt cnt--warning"><b>${n.warning}</b>${dict.cntPlan}</span><span class="cnt cnt--critical"><b>${n.critical}</b>${dict.cntUrgent}</span>`
      : "";
  }
  if (!host) return;
  host.innerHTML = rows
    .map((r) => {
      const k = statusKey(r.status);
      const life = Math.max(0, Math.min(1, r.predicted_rul / thresholds.rul_cap));
      return `<button type="button" class="fm-cell fm-${k}${r.engine_id === selectedEngineId ? " is-selected" : ""}" data-engine-id="${r.engine_id}" style="--life:${life.toFixed(3)}" title="#${r.engine_id} · ${r.predicted_rul.toFixed(1)}"><span>${r.engine_id}</span></button>`;
    })
    .join("");
  host.querySelectorAll<HTMLButtonElement>(".fm-cell").forEach((btn) =>
    btn.addEventListener("click", () => selectEngine(Number(btn.dataset.engineId)))
  );
}

function updateHpcFromSelection(): void {
  const row = fleetMap.get(selectedEngineId) ?? null;
  document.querySelectorAll(".fm-cell.is-selected").forEach((el) => el.classList.remove("is-selected"));
  document.querySelector(`.fm-cell[data-engine-id="${selectedEngineId}"]`)?.classList.add("is-selected");
  const winEl = document.getElementById("cr-window-engine");
  if (winEl) winEl.textContent = `#${selectedEngineId}`;
  const rul = row ? row.predicted_rul : null;
  if (turbofanRig) turbofanRig.setHpcColor(rulHex(rul));

  const rulEl = document.getElementById("live-rul");
  const stEl = document.getElementById("live-status");
  const actEl = document.getElementById("live-action");
  const gLink = document.getElementById("grafana-link") as HTMLAnchorElement | null;
  const navG = document.getElementById("nav-grafana") as HTMLAnchorElement | null;
  const url = `http://localhost:${grafanaPort}/d/fleet-health?var-dataset=test&var-engine_id=${selectedEngineId}`;
  if (gLink) gLink.href = url;
  if (navG) navG.href = url;

  const dict = TRANSLATIONS[currentLang];
  if (!row) {
    if (rulEl) rulEl.textContent = "--";
    if (stEl) {
      stEl.textContent = dict.noData;
      stEl.className = "status-chip status-muted";
    }
    if (actEl) actEl.textContent = "";
    return;
  }
  if (rulEl) {
    rulEl.textContent = row.predicted_rul.toFixed(1);
  }
  const unitEl = document.querySelector<HTMLElement>(".rul-unit");
  if (unitEl) {
    const ci =
      row.rul_low != null && row.rul_high != null
        ? ` · ${dict.range.replace("{a}", String(Math.round(row.rul_low))).replace("{b}", String(Math.round(row.rul_high)))}`
        : "";
    unitEl.textContent = `${dict.cyclesLeft}${ci}`;
  }
  if (stEl) {
    const st = row.status.toUpperCase();
    stEl.textContent =
      st === "CRITICAL" ? dict.statusCritical : st === "WARNING" ? dict.statusWarning : dict.statusNormal;
    stEl.className = `status-chip status-${st.toLowerCase()}`;
  }
  if (actEl) {
    const parts: string[] = [];
    const act = row.recommended_action ?? "";
    const plan = /plan within (\d+)/.exec(act);
    if (act === "inspect now") parts.push(dict.actInspect);
    else if (plan) parts.push(dict.actPlan.replace("{n}", plan[1]));
    else if (act === "monitor") parts.push(dict.actMonitor);
    else if (act) parts.push(act);
    parts.push(`cycle ${row.cycle}`);
    if (row.uncertainty_flag) parts.push(dict.uncertain);
    actEl.textContent = parts.join(" · ");
  }
}

function renderRulCurve(points: Array<{ cycle: number; predicted_rul: number }>): void {
  const svg = document.getElementById("sparkline");
  if (!svg) return;
  const dict = TRANSLATIONS[currentLang];
  const w = 600;
  const h = 280;
  if (!points.length) {
    svg.innerHTML = `<text x="${w / 2}" y="${h / 2}" fill="#8FA7BA" font-size="16" text-anchor="middle">${dict.noData}</text>`;
    return;
  }
  const padL = 40;
  const padR = 10;
  const padT = 12;
  const padB = 30;
  const minC = points[0].cycle;
  const maxC = Math.max(points[points.length - 1].cycle, minC + 1);
  const maxR = Math.max(thresholds.rul_cap, 130);
  const sx = (c: number) => padL + ((c - minC) / (maxC - minC)) * (w - padL - padR);
  const sy = (r: number) => h - padB - (Math.max(0, Math.min(maxR, r)) / maxR) * (h - padT - padB);
  const y0 = sy(0);
  const y20 = sy(thresholds.critical);
  const y50 = sy(thresholds.warning);
  const pts = points.map((p) => `${sx(p.cycle).toFixed(1)},${sy(p.predicted_rul).toFixed(1)}`);
  const last = points[points.length - 1];
  const k = last.predicted_rul < thresholds.critical ? "critical" : last.predicted_rul < thresholds.warning ? "warning" : "normal";
  const stroke = "#FFFFFF";
  const URG = "#E5533D";
  document.body.classList.toggle("rul-urgent", k === "critical");
  const grid = [0, 25, 50, 75, 100, 125]
    .filter((v) => v <= maxR)
    .map((v) => `<line x1="${padL}" x2="${w - padR}" y1="${sy(v).toFixed(1)}" y2="${sy(v).toFixed(1)}" stroke="#C8D4E0" stroke-opacity="0.08"/>
      <text x="${padL - 10}" y="${(sy(v) + 4).toFixed(1)}" text-anchor="end" font-size="13" fill="#8C9AA8">${v}</text>`)
    .join("");
  const cx = sx(last.cycle);
  const cy = sy(last.predicted_rul);
  svg.innerHTML = `
    <defs>
      <linearGradient id="rul-area" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stop-color="${stroke}" stop-opacity="0.10"/>
        <stop offset="1" stop-color="${stroke}" stop-opacity="0"/>
      </linearGradient>
    </defs>
    ${grid}
    <rect x="${padL}" y="${y50.toFixed(1)}" width="${w - padL - padR}" height="${(y20 - y50).toFixed(1)}" fill="#FFFFFF" fill-opacity="0.03"/>
    <rect x="${padL}" y="${y20.toFixed(1)}" width="${w - padL - padR}" height="${(y0 - y20).toFixed(1)}" fill="${URG}" fill-opacity="0.10"/>
    <line x1="${padL}" x2="${w - padR}" y1="${y50.toFixed(1)}" y2="${y50.toFixed(1)}" stroke="#8C9AA8" stroke-opacity="0.6" stroke-dasharray="4 4"/>
    <line x1="${padL}" x2="${w - padR}" y1="${y20.toFixed(1)}" y2="${y20.toFixed(1)}" stroke="${URG}" stroke-opacity="0.8" stroke-dasharray="4 4"/>
    <text x="${w - padR - 6}" y="${(y50 - 7).toFixed(1)}" text-anchor="end" font-size="13" fill="#8C9AA8">${thresholds.warning} · ${dict.bandPlan}</text>
    <text x="${w - padR - 6}" y="${(y20 - 7).toFixed(1)}" text-anchor="end" font-size="13" fill="${URG}">${thresholds.critical} · ${dict.bandUrgent}</text>
    <polygon points="${padL},${y0.toFixed(1)} ${pts.join(" ")} ${cx.toFixed(1)},${y0.toFixed(1)}" fill="url(#rul-area)"/>
    <polyline class="rul-line" fill="none" stroke="${stroke}" stroke-width="2.4" stroke-linejoin="round" points="${pts.join(" ")}"/>
    <line x1="${cx.toFixed(1)}" x2="${cx.toFixed(1)}" y1="${padT}" y2="${y0.toFixed(1)}" stroke="${stroke}" stroke-opacity="0.35"/>
    <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="5" fill="${k === "critical" ? URG : stroke}" stroke="#0A1424" stroke-width="2"/>
    <text x="${padL}" y="${h - 8}" font-size="13" fill="#8C9AA8">${dict.axisCycle} ${minC}</text>
    <text x="${w - padR}" y="${h - 8}" text-anchor="end" font-size="13" fill="#8C9AA8">${dict.axisCycle} ${maxC}</text>
  `;
}

async function loadEngineHistory(eid: number): Promise<void> {
  try {
    const res = await fetch(`/api/engine/${eid}/history?dataset=test`);
    if (!res.ok) return;
    const data = await res.json();
    renderRulCurve(data.points ?? []);
  } catch {
    renderRulCurve([]);
  }
}

async function hydrateLiveData(): Promise<void> {
  const statusInline = document.getElementById("api-status-inline");
  try {
    const [enginesRes, fleetRes, cardRes, driftRes, alertsRes] = await Promise.all([
      fetch("/api/engines?dataset=test"),
      fetch("/api/fleet?dataset=test"),
      fetch("/api/model-card"),
      fetch("/api/drift"),
      fetch("/alerts"),
    ]);
    if (!fleetRes.ok) throw new Error("API unavailable");

    if (statusInline) statusInline.textContent = TRANSLATIONS[currentLang].apiOnline;

    const fleet = await fleetRes.json();
    if (fleet.thresholds) thresholds = fleet.thresholds;
    if (fleet.grafana_port) grafanaPort = fleet.grafana_port;
    fleetMap = new Map((fleet.engines ?? []).map((r: FleetRow) => [Number(r.engine_id), r]));

    const select = document.getElementById("engine-select") as HTMLSelectElement | null;
    if (select && select.options.length === 0 && enginesRes.ok) {
      const engData = await enginesRes.json();
      for (const e of engData.engines ?? []) {
        const opt = document.createElement("option");
        opt.value = String(e.engine_id);
        const row = fleetMap.get(Number(e.engine_id));
        opt.textContent = row
          ? `#${e.engine_id} — ${row.predicted_rul.toFixed(1)} · ${(() => {
              const d = TRANSLATIONS[currentLang];
              const st = row.status.toUpperCase();
              return (st === "CRITICAL" ? d.statusCritical : st === "WARNING" ? d.statusWarning : d.statusNormal).replace(/^[^A-Za-zÀ-ÿ]+/, "");
            })()}`
          : `#${e.engine_id}`;
        select.appendChild(opt);
      }
      select.value = String(selectedEngineId);
      select.addEventListener("change", () => {
        selectedEngineId = Number(select.value);
        updateHpcFromSelection();
        void loadEngineHistory(selectedEngineId);
      });
    }

    if (cardRes.ok) {
      const card = await cardRes.json();
      const items: Array<{ key: string; label: string; rmse: number }> = (card.comparison ?? []).filter(
        (x: { key: string }) => x.key !== "lstm_v6"
      );
      if (items.length) lastModels = items;
    }

    if (driftRes.ok) {
      lastDrift = await driftRes.json();
    }

    const ul = document.getElementById("alerts-list");
    if (ul) {
      const critEngines = Array.from(fleetMap.values())
        .filter((r) => r.status.toUpperCase() === "CRITICAL")
        .sort((a, b) => a.predicted_rul - b.predicted_rul)
        .slice(0, 4);
      if (critEngines.length) {
        ul.innerHTML = critEngines
          .map(
            (e) =>
              `<li><button type="button" class="alert-pick" data-engine-id="${e.engine_id}">${TRANSLATIONS[currentLang].alertItem.replace("{id}", String(e.engine_id)).replace("{rul}", e.predicted_rul.toFixed(1))}</button></li>`
          )
          .join("");
        ul.querySelectorAll<HTMLButtonElement>(".alert-pick").forEach((btn) => {
          btn.addEventListener("click", () => {
            const eid = Number(btn.dataset.engineId);
            if (Number.isFinite(eid)) selectEngine(eid);
          });
        });
      } else if (alertsRes.ok) {
        const al = await alertsRes.json();
        const rows = (al.alerts ?? []).slice(0, 3);
        ul.innerHTML = rows.length
          ? rows.map((a: { title?: string }) => `<li>${a.title || "Alerte"}</li>`).join("")
          : `<li class="empty">${TRANSLATIONS[currentLang].noAlerts}</li>`;
      } else {
        ul.innerHTML = `<li class="empty">${TRANSLATIONS[currentLang].noAlerts}</li>`;
      }
    }

    renderAllDiagrams();
    renderFleetMap();
    updateHpcFromSelection();
    await loadEngineHistory(selectedEngineId);
  } catch {
    if (statusInline) statusInline.textContent = TRANSLATIONS[currentLang].apiOffline;
    renderAllDiagrams();
    updateHpcFromSelection();
  } finally {
    loader.markDataReady();
  }
}

function init3D(): void {
  const canvas = document.getElementById("scene-canvas") as HTMLCanvasElement;
  let renderer: THREE.WebGLRenderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
  } catch {
    document.getElementById("webgl-fallback")?.classList.remove("hidden");
    loader.markSceneReady();
    return;
  }

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  renderer.localClippingEnabled = true;
  renderer.toneMapping = THREE.NeutralToneMapping;
  renderer.toneMappingExposure = 1.0;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(34, window.innerWidth / window.innerHeight, 0.05, 400);

  const manager = new THREE.LoadingManager();
  manager.onProgress = (_url, loaded, total) => {
    if (total > 0) loader.setResourceProgress(0.1 + 0.85 * (loaded / total));
  };
  manager.onLoad = () => loader.setResourceProgress(1);
  manager.onError = () => loader.markSceneReady();

  // Real captured sky (Poly Haven, CC0): photographed panorama as background,
  // and its HDR version as the image-based lighting for paint and metal.
  const pmrem = new THREE.PMREMGenerator(renderer);
  new RGBELoader(manager).load("/sky/sky_1k.hdr", (hdr) => {
    hdr.mapping = THREE.EquirectangularReflectionMapping;
    scene.environment = pmrem.fromEquirectangular(hdr).texture;
    hdr.dispose();
  });
  // Sky + volumetric cumulus are ray-marched in their own pass (scene/clouds.ts);
  // the HDR sky above only provides reflections and lighting on paint and metal.
  scene.background = null;
  scene.environmentIntensity = 0.55;

  // Low golden-hour sun, taken from the panorama (u 0.566, v 0.446 -> elevation ~10 deg).
  // The sky is turned so the sun sits just behind the aircraft in the hero shot.
  const SKY_YAW = 1.15;
  scene.environmentRotation.set(0, SKY_YAW, 0);
  const sunDir = new THREE.Vector3(Math.cos(0.415) * 0.985, 0.174, Math.sin(0.415) * 0.985)
    .applyEuler(new THREE.Euler(0, SKY_YAW, 0));
  const sun = new THREE.DirectionalLight(0xffb377, 2.6);
  sun.position.copy(sunDir).multiplyScalar(30);
  scene.add(sun);
  // night: a cool instrument-panel rim light takes over from the sun
  const SUN_DUSK = new THREE.Color(0xffb377);
  const SUN_NIGHT = new THREE.Color(0x6f8fb8);
  const rim = new THREE.DirectionalLight(0x58d0ff, 0);
  rim.position.set(6, 4, -10);
  scene.add(rim);
  const clouds = buildCloudSky(manager);
  renderer.autoClear = false;

  const airplane = buildAirplane(manager);
  const flight = new THREE.Group(); // gentle flight motion lives here
  flight.add(airplane.root);
  scene.add(flight);

  const engine = new THREE.Group();
  const turbofan = buildTurbofan(new THREE.Vector3());
  turbofanRig = turbofan;
  engine.add(turbofan.root);
  const flow = buildTelemetryFlow(new THREE.Vector3());
  flow.setColors(activePalette.dataHex, activePalette.driftHex);
  engine.add(flow.root);
  engine.visible = false;
  airplane.root.add(engine);
  updateHpcFromSelection();

  // Leader-line callouts (Fan, HPC, Turbines) in the cutaway scenes only
  const SHOW_LABELS = ["lblFan", "lblHpc", "lblTurb"] as const;
  const LABEL_OFFSETS: Record<string, [number, number]> = {
    lblFan: [-95, -92],
    lblHpc: [0, -125],
    lblTurb: [105, -88],
  };
  const labelsLayer = document.getElementById("labels-layer")!;
  const leadersSvg = document.getElementById("leaders-svg")!;
  const labelEls: Record<string, HTMLDivElement> = {};
  const leaderLines: Record<string, SVGLineElement> = {};
  for (const key of SHOW_LABELS) {
    const div = document.createElement("div");
    div.className = key === "lblHpc" ? "stage-label hpc" : "stage-label";
    div.dataset.i18n = key;
    div.textContent = TRANSLATIONS[currentLang][key] ?? key;
    labelsLayer.appendChild(div);
    labelEls[key] = div;
    const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
    line.setAttribute("stroke", key === "lblHpc" ? "#E3515B" : "#F4F6F8");
    line.setAttribute("stroke-width", "1.4");
    line.setAttribute("opacity", "0");
    leadersSvg.appendChild(line);
    leaderLines[key] = line;
  }

  let engineReady = false;
  let camCurve: THREE.CatmullRomCurve3 | null = null;
  let lookCurve: THREE.CatmullRomCurve3 | null = null;

  airplane.ready.then((f) => {
    const k = (f.radius * 0.9) / 0.505; // turbofan fan-tip radius is 0.505 in its own units
    engine.position.copy(f.anchor);
    engine.scale.set(k * 0.78, k, k); // shorten the core so every blade row stays inside the A320 nacelle
    engineReady = true;
    const A = f.anchor;
    const r = (x: number, y: number, z: number) => new THREE.Vector3(A.x + x * k, A.y + y * k, A.z + z * k);

    // One continuous dolly: wide air-to-air shot -> push onto the near engine -> into the HPC
    camCurve = new THREE.CatmullRomCurve3(
      [
        new THREE.Vector3(-22.33, -5.61, 9.8), // 0 hero: fitted to the approved mock-up (long lens, from below/front, nose right once mirrored)
        new THREE.Vector3(-8.5, 1.6, 11.0), // 1 closing in
        r(-2.4, 0.35, 4.2), //                   2 engine fills the frame, nacelle opening
        r(-0.25, 0.45, 3.4), //                  3 HPC close-up
        r(0.4, 0.6, 3.9), //                    4 sensors
        r(0.3, 1.1, 4.6), //                    5 pipeline
        r(-0.5, 0.65, 4.1), //                   6 models
        r(0.15, 0.55, 3.7), //                   7 drift
        r(-0.15, 0.45, 3.4), //                   8 live HPC
      ],
      false,
      "centripetal"
    );
    lookCurve = new THREE.CatmullRomCurve3(
      [
        new THREE.Vector3(-6.24, -1.98, 4.82),
        new THREE.Vector3(A.x * 0.6 - 0.4 * k, A.y * 0.6, A.z * 0.6),
        // engine kept on the left half of the (mirrored) frame, text column on the right
        r(-0.55, 0, 0),
        r(-0.8, 0, 0),
        r(-0.75, 0, 0),
        r(-0.75, 0.3, 0),
        r(-0.8, 0.1, 0),
        r(-0.8, 0.08, 0),
        r(-0.85, -0.12, 0),
      ],
      false,
      "centripetal"
    );
    loader.markSceneReady();
    // dev-only handle used to fit the hero camera to the approved mock-up (stripped from builds)
    if (import.meta.env.DEV) (window as unknown as Record<string, unknown>).__argus = { THREE, camera, airplane, flight };
  });

  let targetProgress = 0;
  let smoothProgress = 0;
  ScrollTrigger.create({
    trigger: "#story",
    start: "top top",
    end: "bottom bottom",
    onUpdate: (self) => {
      targetProgress = self.progress;
      const fill = document.getElementById("progress-fill");
      if (fill) fill.style.width = `${(self.progress * 100).toFixed(1)}%`;
    },
  });

  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let lenis: Lenis | null = null;
  if (!reduced) {
    lenis = new Lenis({ duration: 1.1, smoothWheel: true });
    lenis.on("scroll", ScrollTrigger.update);
  }

  // header hides while scrolling down, returns on scroll up
  const topbar = document.querySelector<HTMLElement>(".topbar");
  let lastY = window.scrollY;
  window.addEventListener("scroll", () => {
    const y = window.scrollY;
    topbar?.classList.toggle("is-hidden", y > lastY && y > 140);
    lastY = y;
  }, { passive: true });

  let baseOff: [number, number] = [0, 0];
  const winTarget = new THREE.Vector3();
  const updateProjection = () => {
    const w = window.innerWidth;
    const h = window.innerHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    if (w >= 960) baseOff = [-w * 0.14, 0];
    else if (w / h < 1) baseOff = [-w * 0.5, -h * 0.17]; // portrait: aircraft below the headline
    else baseOff = [0, 0];
    camera.setViewOffset(w, h, baseOff[0], baseOff[1], w, h);
    camera.updateProjectionMatrix();
    clouds.resize(w * renderer.getPixelRatio(), h * renderer.getPixelRatio());
  };
  updateProjection();
  window.addEventListener("resize", updateProjection);

  // The hero composition was fitted in a 1760x893 window; narrower windows keep the same
  // horizontal framing (the vertical field opens up) so the aircraft never clips at the sides.
  const BASE_FOV = 34;
  const HERO_FOV = 15.87;
  const HERO_ASPECT = 1760 / 893;
  const heroFov = (aspect: number) =>
    aspect >= HERO_ASPECT ? HERO_FOV
      : THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(HERO_FOV / 2)) * HERO_ASPECT / Math.max(aspect, 0.3)));

  const clamp01 = (v: number) => Math.max(0, Math.min(1, v));
  const seg = (p: number, a: number, b: number) => clamp01((p - a) / (b - a));
  const proj = new THREE.Vector3();
  const camPos = new THREE.Vector3();
  const lookAtPos = new THREE.Vector3();
  const clock = new THREE.Clock();
  let lastNight = -1;
  let lastTake = -1;
  let lastChapter = "";

  function tick(now: number): void {
    requestAnimationFrame(tick);
    if (lenis) lenis.raf(now);
    const dt = Math.min(clock.getDelta(), 0.05);
    const t = clock.getElapsedTime();

    smoothProgress = reduced ? targetProgress : THREE.MathUtils.damp(smoothProgress, targetProgress, 5, dt);
    const p = smoothProgress;

    // airliner in flight: slow pitch/roll/heave, fading out as we get close to the engine
    const air = reduced ? 0 : 1 - seg(p, 0.14, 0.24) * 0.85;
    flight.rotation.z = air * (0.035 + Math.sin(t * 0.42) * 0.012);
    flight.rotation.x = air * Math.sin(t * 0.31) * 0.014;
    flight.rotation.y = air * Math.sin(t * 0.17) * 0.02;
    flight.position.y = air * Math.sin(t * 0.55) * 0.09;

    const cutAmt = seg(p, 0.15, 0.24);
    airplane.setCutaway(cutAmt);
    engine.visible = engineReady && cutAmt > 0.02; // cutaway turbofan only once the nacelle opens
    const spin = reduced ? 1.2 : 9.0; // rad/s, fan visibly turning
    airplane.setFanAngle(t * spin);
    for (const g of turbofan.spinningGroups) g.rotation.x = t * spin;

    turbofan.setFocusHpc(Math.max(seg(p, 0.28, 0.38) * (1 - seg(p, 0.47, 0.55)), seg(p, 0.86, 0.94)));
    const sensorAmt = seg(p, 0.45, 0.52) * (1 - seg(p, 0.62, 0.68));
    const pipeAmt = seg(p, 0.58, 0.64) * (1 - seg(p, 0.78, 0.84));
    const driftAmt = seg(p, 0.76, 0.82) * (1 - seg(p, 0.9, 0.94));
    flow.update(t, sensorAmt, pipeAmt, driftAmt);

    if (camCurve && lookCurve) {
      camCurve.getPoint(clamp01(p), camPos);
      lookCurve.getPoint(clamp01(p), lookAtPos);
      // hand-held camera breathing, very small
      if (!reduced) camPos.y += Math.sin(t * 0.7) * 0.02 * (1 + 4 * air);
      camera.position.copy(camPos);
      camera.lookAt(lookAtPos);
      // hero uses a long lens (as in the mock-up), opening to the normal lens as the camera dollies in
      const fov = THREE.MathUtils.lerp(heroFov(Math.max(camera.aspect, 0.72)), BASE_FOV, THREE.MathUtils.smoothstep(p, 0, 0.13));
      if (Math.abs(fov - camera.fov) > 1e-3) { camera.fov = fov; camera.updateProjectionMatrix(); }
    } else {
      camera.position.set(-16.0, 4.2, 19.5);
      camera.lookAt(-3.4, 0.6, 1.0);
    }
    camera.updateMatrixWorld();
    // control room: pull back and slide the engine into the "live 3D view" window (left cell)
    const tk = THREE.MathUtils.smoothstep(p, 0.945, 0.995);
    {
      const w = window.innerWidth;
      const h = window.innerHeight;
      if (tk > 0.001 && engineReady) {
        engine.getWorldPosition(winTarget);
        camera.position.sub(winTarget).multiplyScalar(1 + 2.5 * tk).add(winTarget);
        camera.lookAt(winTarget);
        camera.setViewOffset(w, h, baseOff[0], baseOff[1], w, h);
        camera.updateMatrixWorld();
        proj.copy(winTarget).project(camera);
        const u = (proj.x * 0.5 + 0.5) * w;
        const ys = (-proj.y * 0.5 + 0.5) * h;
        const tx = w - 0.175 * w; // canvas is mirrored: window centre is 17.5 % from the left
        const ty = 0.41 * h;
        camera.setViewOffset(w, h, baseOff[0] + (u - tx) * tk, baseOff[1] + (ys - ty) * tk, w, h);
      } else if (camera.view && (camera.view.offsetX !== baseOff[0] || camera.view.offsetY !== baseOff[1])) {
        camera.setViewOffset(w, h, baseOff[0], baseOff[1], w, h);
      }
    }
    // drift section -> live fleet: sunset turns into a midnight control room
    const night = THREE.MathUtils.smoothstep(p, 0.86, 0.97);
    sun.intensity = THREE.MathUtils.lerp(2.6, 0.45, night);
    sun.color.copy(SUN_DUSK).lerp(SUN_NIGHT, night);
    rim.intensity = 1.6 * night + 1.4 * tk;
    scene.environmentIntensity = THREE.MathUtils.lerp(0.55, 0.16, night);
    // last stretch: the control room takes over the whole screen
    const take = THREE.MathUtils.smoothstep(p, 0.945, 0.995);
    if (Math.abs(night - lastNight) > 0.003 || Math.abs(take - lastTake) > 0.003) {
      lastNight = night;
      lastTake = take;
      const root = document.documentElement.style;
      root.setProperty("--night", night.toFixed(3));
      root.setProperty("--take", take.toFixed(3));
      // brief cinematic letterbox while the light changes
      root.setProperty("--lb", (4 * night * (1 - night) * (1 - take)).toFixed(3));
      document.body.classList.toggle("is-night", night > 0.5);
      document.body.classList.toggle("cr-on", take > 0.6);
      document.body.classList.toggle("cr-vis", take > 0.002);
    }
    const chapter = String(Math.min(8, Math.round(p * 8))).padStart(2, "0");
    if (chapter !== lastChapter) {
      lastChapter = chapter;
      const el = document.getElementById("chapter-num");
      if (el) el.textContent = chapter;
      document.documentElement.style.setProperty("--chapter", String(Number(chapter) / 8));
    }
    clouds.render(renderer, reduced ? 0 : t, 1.0 + 0.35 * seg(p, 0, 0.3) + 0.06 * night, night);
    renderer.clearDepth();
    renderer.render(scene, camera);

    const labelsOp = seg(p, 0.21, 0.25) * (1 - seg(p, 0.37, 0.41));
    for (const key of SHOW_LABELS) {
      const obj = turbofan.anchors[key];
      const el = labelEls[key];
      const line = leaderLines[key];
      if (!obj || !el || !line) continue;
      if (labelsOp < 0.05 || !engineReady) {
        el.style.opacity = "0";
        line.setAttribute("opacity", "0");
        continue;
      }
      obj.getWorldPosition(proj);
      proj.project(camera);
      const ax = (-proj.x * 0.5 + 0.5) * window.innerWidth; // canvas is mirrored (scaleX -1)
      const ay = (-proj.y * 0.5 + 0.5) * window.innerHeight;
      const [ox, oy] = LABEL_OFFSETS[key] ?? [0, -90];
      const lx = Math.max(90, Math.min(window.innerWidth - 90, ax - ox));
      const ly = Math.max(76, Math.min(window.innerHeight - 60, ay + oy));
      el.style.left = `${lx.toFixed(1)}px`;
      el.style.top = `${ly.toFixed(1)}px`;
      el.style.opacity = String(labelsOp);
      line.setAttribute("x1", ax.toFixed(1));
      line.setAttribute("y1", ay.toFixed(1));
      line.setAttribute("x2", lx.toFixed(1));
      line.setAttribute("y2", (ly + 12).toFixed(1));
      line.setAttribute("opacity", (labelsOp * 0.85).toFixed(2));
    }
  }
  requestAnimationFrame(tick);
}

// ---------- editorial motion: headings rise word by word, copy follows ----------
let revealTriggers: ScrollTrigger[] = [];
function splitWords(el: HTMLElement): void {
  const nodes = Array.from(el.childNodes);
  el.textContent = "";
  const wrap = (n: Node) => {
    const o = document.createElement("span");
    o.className = "w";
    const i = document.createElement("span");
    i.className = "wi";
    i.append(n);
    o.append(i);
    el.append(o);
  };
  for (const n of nodes) {
    if (n.nodeType === Node.TEXT_NODE) {
      for (const part of (n.textContent ?? "").split(/(\s+)/)) {
        if (!part) continue;
        if (/^\s+$/.test(part)) el.append(document.createTextNode(" "));
        else wrap(document.createTextNode(part));
      }
    } else wrap(n.cloneNode(true));
  }
}
function revealHeadings(): void {
  revealTriggers.forEach((t) => t.kill());
  revealTriggers = [];
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  document.querySelectorAll<HTMLElement>(".scene h1, .scene h2").forEach((el) => {
    splitWords(el);
    const tw = gsap.fromTo(
      el.querySelectorAll(".wi"),
      { yPercent: 115, rotate: 4 },
      { yPercent: 0, rotate: 0, duration: 1.1, ease: "expo.out", stagger: 0.07, paused: true }
    );
    revealTriggers.push(
      ScrollTrigger.create({ trigger: el, start: "top 88%", end: "bottom top", onEnter: () => tw.play(), onEnterBack: () => tw.play(), onLeaveBack: () => tw.reverse() })
    );
  });
  document.querySelectorAll<HTMLElement>(".scene p, .scene .ledger, .scene .diagram-slot, .scene .scroll-cue, .scene .big-stat").forEach((el) => {
    const tw = gsap.fromTo(el, { y: 28, opacity: 0 }, { y: 0, opacity: 1, duration: 1.0, ease: "power3.out", delay: 0.25, paused: true });
    revealTriggers.push(
      ScrollTrigger.create({ trigger: el, start: "top 92%", onEnter: () => tw.play(), onEnterBack: () => tw.play(), onLeaveBack: () => tw.reverse() })
    );
  });
}

function startClock(): void {
  const el = document.getElementById("cr-clock");
  const tickClock = () => {
    if (el) el.textContent = new Date().toLocaleTimeString(currentLang === "fr" ? "fr-FR" : "en-GB", { hour12: false });
  };
  tickClock();
  window.setInterval(tickClock, 1000);
}

applyLanguage(currentLang);
revealHeadings();
startClock();
renderAllDiagrams();
document.getElementById("lang-toggle")?.addEventListener("click", () => {
  currentLang = currentLang === "fr" ? "en" : "fr";
  const btn = document.getElementById("lang-toggle");
  if (btn) btn.textContent = currentLang === "fr" ? "EN" : "FR";
  applyLanguage(currentLang);
  renderAllDiagrams();
  renderFleetMap();
  updateHpcFromSelection();
  void loadEngineHistory(selectedEngineId);
  revealHeadings();
});

init3D();
void hydrateLiveData();
window.setInterval(() => void hydrateLiveData(), 15000);
