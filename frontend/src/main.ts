import "./style.css";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import Lenis from "lenis";

import thresholdsConfig from "../../config/thresholds.json";
import { PROJECT_NAME, PROJECT_SLOGAN, TEAM_LINE } from "./brand";
import { applyLanguage, Lang, TRANSLATIONS } from "./i18n";
import { applyPaletteTokens, ArgusPalette, resolvePalette } from "./palettes";
import { initLoader } from "./loader";
import { initCinema, setCinemaLive } from "./cinema";
import {
  renderDriftDiagram,
  renderModelChart,
  renderPipelineDiagram,
} from "./diagrams";
import { buildAirplane } from "./scene/airplane";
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
const heroTag = document.getElementById("brand-hero-tag");
if (heroTag) heroTag.textContent = PROJECT_NAME;
const heroSlogan = document.getElementById("brand-hero-slogan");
if (heroSlogan) heroSlogan.textContent = PROJECT_SLOGAN;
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
  if (pipeSlot) renderPipelineDiagram(pipeSlot);
  const modelSlot = document.getElementById("model-chart");
  if (modelSlot) renderModelChart(modelSlot, lastModels);
  const driftSlot = document.getElementById("drift-diagram");
  if (driftSlot) renderDriftDiagram(driftSlot, lastDrift);
}

function rulHex(rul: number | null): number {
  if (rul === null) return activePalette.healthyHex;
  if (rul < thresholds.critical) return activePalette.criticalHex;
  if (rul < thresholds.warning) return activePalette.warningHex;
  return activePalette.healthyHex;
}

function updateHpcFromSelection(): void {
  const row = fleetMap.get(selectedEngineId) ?? null;
  const rul = row ? row.predicted_rul : null;
  if (turbofanRig) turbofanRig.setHpcColor(rulHex(rul));
  setCinemaLive(row);
  const liveTxt = document.getElementById("nav-live-text");
  if (liveTxt && fleetMap.size) {
    let crit = 0;
    fleetMap.forEach((r) => { if (r.status.toUpperCase() === "CRITICAL") crit += 1; });
    liveTxt.textContent = currentLang === "fr"
      ? `${fleetMap.size} moteurs · ${crit} critiques`
      : `${fleetMap.size} engines · ${crit} critical`;
  }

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
        ? ` · IC ${Math.round(row.rul_low)}–${Math.round(row.rul_high)}`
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
    if (row.recommended_action) parts.push(row.recommended_action);
    parts.push(`cycle ${row.cycle}`);
    if (row.uncertainty_flag) parts.push(row.uncertainty_flag);
    actEl.textContent = parts.join(" · ");
  }
}

function renderRulCurve(points: Array<{ cycle: number; predicted_rul: number }>): void {
  const svg = document.getElementById("sparkline");
  if (!svg) return;
  if (!points.length) {
    svg.innerHTML = `<text x="210" y="72" fill="#5A4B5A" font-size="12" text-anchor="middle">${TRANSLATIONS[currentLang].noData}</text>`;
    return;
  }
  const w = 420;
  const h = 140;
  const padL = 34;
  const padR = 14;
  const padT = 10;
  const padB = 22;
  const minC = points[0].cycle;
  const maxC = Math.max(points[points.length - 1].cycle, minC + 1);
  const maxR = Math.max(thresholds.rul_cap, 130);
  const sx = (c: number) => padL + ((c - minC) / (maxC - minC)) * (w - padL - padR);
  const sy = (r: number) => h - padB - (Math.max(0, Math.min(maxR, r)) / maxR) * (h - padT - padB);

  const y0 = sy(0);
  const y20 = sy(thresholds.critical);
  const y50 = sy(thresholds.warning);
  const y130 = sy(maxR);
  const poly = points.map((p) => `${sx(p.cycle).toFixed(1)},${sy(p.predicted_rul).toFixed(1)}`).join(" ");
  const last = points[points.length - 1];
  const stroke =
    last.predicted_rul < thresholds.critical
      ? "#E3515B"
      : last.predicted_rul < thresholds.warning
      ? "#8B2E3D"
      : "#2F4A72";

  svg.innerHTML = `
    <!-- Shaded warning (20..50) and critical (0..20) bands -->
    <rect x="${padL}" y="${y50.toFixed(1)}" width="${w - padL - padR}" height="${(y20 - y50).toFixed(1)}" fill="#FFE3D6" fill-opacity="0.65" />
    <rect x="${padL}" y="${y20.toFixed(1)}" width="${w - padL - padR}" height="${(y0 - y20).toFixed(1)}" fill="#FFC6B8" fill-opacity="0.72" />
    <line x1="${padL}" y1="${y50.toFixed(1)}" x2="${w - padR}" y2="${y50.toFixed(1)}" stroke="#8B2E3D" stroke-width="1" stroke-dasharray="4 3" />
    <line x1="${padL}" y1="${y20.toFixed(1)}" x2="${w - padR}" y2="${y20.toFixed(1)}" stroke="#E3515B" stroke-width="1.2" stroke-dasharray="4 3" />
    <line x1="${padL}" y1="${y130.toFixed(1)}" x2="${padL}" y2="${y0.toFixed(1)}" stroke="#2F4A72" stroke-opacity="0.35" />
    <line x1="${padL}" y1="${y0.toFixed(1)}" x2="${w - padR}" y2="${y0.toFixed(1)}" stroke="#2F4A72" stroke-opacity="0.35" />
    <text x="${padL - 5}" y="${y130 + 4}" text-anchor="end" font-size="9.5" fill="#5A4B5A">${maxR}</text>
    <text x="${padL - 5}" y="${y50 + 3}" text-anchor="end" font-size="9.5" font-weight="700" fill="#8B2E3D">50</text>
    <text x="${padL - 5}" y="${y20 + 3}" text-anchor="end" font-size="9.5" font-weight="700" fill="#E3515B">20</text>
    <text x="${padL - 5}" y="${y0 + 3}" text-anchor="end" font-size="9.5" fill="#5A4B5A">0</text>
    <text x="${padL}" y="${h - 5}" font-size="9.5" fill="#5A4B5A">c.${minC}</text>
    <text x="${w - padR}" y="${h - 5}" text-anchor="end" font-size="9.5" fill="#5A4B5A">c.${maxC}</text>
    <polyline fill="none" stroke="${stroke}" stroke-width="2.6" stroke-linejoin="round" points="${poly}" />
    <circle cx="${sx(last.cycle).toFixed(1)}" cy="${sy(last.predicted_rul).toFixed(1)}" r="4.5" fill="${stroke}" stroke="#FFF7F2" stroke-width="1.5" />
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
          ? `#${e.engine_id} — RUL ${row.predicted_rul.toFixed(1)} (${row.status})`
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
              `<li><button type="button" class="alert-pick" data-engine-id="${e.engine_id}">Moteur ${e.engine_id} — RUL ${e.predicted_rul.toFixed(1)} — critique</button></li>`
          )
          .join("");
        ul.querySelectorAll<HTMLButtonElement>(".alert-pick").forEach((btn) => {
          btn.addEventListener("click", () => {
            const eid = Number(btn.dataset.engineId);
            if (!Number.isFinite(eid)) return;
            selectedEngineId = eid;
            const sel = document.getElementById("engine-select") as HTMLSelectElement | null;
            if (sel) sel.value = String(eid);
            updateHpcFromSelection();
            void loadEngineHistory(eid);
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
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "high-performance" });
  } catch {
    document.getElementById("webgl-fallback")?.classList.remove("hidden");
    loader.markSceneReady();
    return;
  }

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  renderer.localClippingEnabled = true;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = activePalette.exposure;

  const scene = new THREE.Scene();
  // Transparent WebGL background lets the warm #FFE3D6 -> #FFF7F2 -> #EEF0F6 sky gradient shine cleanly
  scene.background = null;

  const pmrem = new THREE.PMREMGenerator(renderer);
  const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environment = envTex;
  scene.environmentIntensity = activePalette.mode === "light" ? 0.58 : 0.45;
  loader.setResourceProgress(0.45);

  // Calibrated daylight studio three-point lighting
  const keyLight = new THREE.DirectionalLight(0xfffaf5, 2.0);
  keyLight.position.set(-6, 9, 10);
  scene.add(keyLight);

  const rimLight = new THREE.DirectionalLight(0xffc6b8, 1.15);
  rimLight.position.set(7, 4, -7);
  scene.add(rimLight);

  const fillLight = new THREE.HemisphereLight(0xfff7f2, 0x2f4a72, 0.72);
  scene.add(fillLight);

  const camera = new THREE.PerspectiveCamera(38, window.innerWidth / window.innerHeight, 0.1, 100);
  camera.position.set(-7.6, 2.5, 11.2);

  const loadingManager = new THREE.LoadingManager();
  loadingManager.onProgress = (_url, loaded, total) => {
    if (total > 0) loader.setResourceProgress(0.3 + 0.65 * (loaded / total));
  };
  loadingManager.onLoad = () => {
    loader.setResourceProgress(1.0);
    loader.markSceneReady();
  };
  loadingManager.onError = () => {
    loader.markSceneReady();
  };

  const clipPlane = new THREE.Plane(new THREE.Vector3(0, 0, -1), 4.5);
  const airplane = buildAirplane(clipPlane, loadingManager);
  scene.add(airplane.root);

  const turbofan = buildTurbofan(airplane.leftNacelleAnchor);
  turbofanRig = turbofan;
  airplane.root.add(turbofan.root);

  const flow = buildTelemetryFlow(airplane.leftNacelleAnchor);
  flow.setColors(activePalette.dataHex, activePalette.driftHex);
  airplane.root.add(flow.root);
  loader.setResourceProgress(0.3);

  // At most 3 crisp navy-on-ivory leader-line callouts (Fan, HPC, Turbines), never occluded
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
    line.setAttribute("stroke", key === "lblHpc" ? "#E3515B" : "#2F4A72");
    line.setAttribute("stroke-width", "1.4");
    line.setAttribute("opacity", "0");
    leadersSvg.appendChild(line);
    leaderLines[key] = line;
  }

  // Smooth spline camera path: hero airliner -> continuous zoom into left underwing turbofan cutaway
  const A = airplane.leftNacelleAnchor;
  const camCurve = new THREE.CatmullRomCurve3(
    [
      new THREE.Vector3(-7.6, 2.5, 11.2),                     // Scene 0: A320 hero 3/4 view
      new THREE.Vector3(-4.2, 2.8, 10.4),                     // Scene 1: forward orbit
      new THREE.Vector3(A.x - 0.35, A.y + 0.55, A.z + 2.85),  // Scene 2: nacelle cutaway
      new THREE.Vector3(A.x - 0.05, A.y + 0.28, A.z + 1.95),  // Scene 3: HPC close-up
      new THREE.Vector3(A.x + 0.32, A.y + 0.48, A.z + 2.55),  // Scene 4: 14 sensors
      new THREE.Vector3(A.x + 0.25, A.y + 0.9, A.z + 3.35),   // Scene 5: pipeline flow
      new THREE.Vector3(A.x - 0.45, A.y + 0.55, A.z + 2.85),  // Scene 6: models
      new THREE.Vector3(A.x + 0.15, A.y + 0.45, A.z + 2.45),  // Scene 7: drift
      new THREE.Vector3(A.x - 0.08, A.y + 0.36, A.z + 2.25),  // Scene 8: live HPC
    ],
    false,
    "centripetal"
  );

  const lookCurve = new THREE.CatmullRomCurve3(
    [
      new THREE.Vector3(-1.4, -0.1, 0.0),
      new THREE.Vector3(0.2, -0.2, 0.0),
      new THREE.Vector3(A.x, A.y, A.z),
      new THREE.Vector3(A.x - 0.06, A.y, A.z),
      new THREE.Vector3(A.x + 0.05, A.y, A.z),
      new THREE.Vector3(A.x + 0.05, A.y + 0.3, A.z),
      new THREE.Vector3(A.x, A.y + 0.1, A.z),
      new THREE.Vector3(A.x, A.y + 0.08, A.z),
      new THREE.Vector3(A.x - 0.06, A.y - 0.18, A.z),
    ],
    false,
    "centripetal"
  );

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
    lenis = new Lenis({ duration: 1.0, smoothWheel: true });
    lenis.on("scroll", ScrollTrigger.update);
  }

  const updateProjection = () => {
    const w = window.innerWidth;
    const h = window.innerHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    if (w >= 960) {
      camera.setViewOffset(w, h, -w * 0.14, 0, w, h);
    } else {
      camera.clearViewOffset();
    }
    camera.updateProjectionMatrix();
  };
  updateProjection();
  window.addEventListener("resize", updateProjection);

  const clamp01 = (v: number) => Math.max(0, Math.min(1, v));
  const seg = (p: number, a: number, b: number) => clamp01((p - a) / (b - a));
  const proj = new THREE.Vector3();
  const camPos = new THREE.Vector3();
  const lookAtPos = new THREE.Vector3();
  const clock = new THREE.Clock();
  let firstFrameDone = false;

  function tick(now: number): void {
    requestAnimationFrame(tick);
    if (lenis) lenis.raf(now);
    const dt = Math.min(clock.getDelta(), 0.05);
    const t = clock.getElapsedTime();

    smoothProgress = reduced ? targetProgress : THREE.MathUtils.damp(smoothProgress, targetProgress, 7, dt);
    const p = smoothProgress;

    const cutAmt = seg(p, 0.13, 0.22);
    const bankAmt = 1.0 - seg(p, 0.12, 0.24);
    airplane.root.rotation.z = bankAmt * (0.05 + (reduced ? 0 : Math.sin(t * 0.5) * 0.018));

    clipPlane.constant = THREE.MathUtils.lerp(4.5, A.z - 0.04, cutAmt);
    (airplane.leftCowlWire.material as THREE.LineBasicMaterial).opacity = cutAmt * 0.24;

    const spinSpeed = reduced ? 0.5 : 3.6;
    for (const g of turbofan.spinningGroups) g.rotation.x = t * spinSpeed;

    const hpcFocus = Math.max(
      seg(p, 0.28, 0.38) * (1.0 - seg(p, 0.47, 0.55)),
      seg(p, 0.86, 0.94)
    );
    turbofan.setFocusHpc(hpcFocus);

    const sensorAmt = seg(p, 0.45, 0.52) * (1.0 - seg(p, 0.62, 0.68));
    const pipeAmt = seg(p, 0.58, 0.64) * (1.0 - seg(p, 0.78, 0.84));
    const driftAmt = seg(p, 0.76, 0.82) * (1.0 - seg(p, 0.90, 0.94));
    flow.update(t, sensorAmt, pipeAmt, driftAmt);

    camCurve.getPointAt(clamp01(p), camPos);
    lookCurve.getPointAt(clamp01(p), lookAtPos);
    camera.position.copy(camPos);
    camera.lookAt(lookAtPos);
    renderer.render(scene, camera);

    if (!firstFrameDone) {
      firstFrameDone = true;
      loader.markSceneReady();
    }

    // Crisp leader-line labels ONLY in Scenes 2-3, offset outside geometry
    const labelsOp = seg(p, 0.21, 0.25) * (1.0 - seg(p, 0.37, 0.41));
    for (const key of SHOW_LABELS) {
      const obj = turbofan.anchors[key];
      const el = labelEls[key];
      const line = leaderLines[key];
      if (!obj || !el || !line) continue;
      if (labelsOp < 0.05) {
        el.style.opacity = "0";
        line.setAttribute("opacity", "0");
        continue;
      }
      obj.getWorldPosition(proj);
      proj.project(camera);
      const ax = (proj.x * 0.5 + 0.5) * window.innerWidth;
      const ay = (-proj.y * 0.5 + 0.5) * window.innerHeight;
      const [ox, oy] = LABEL_OFFSETS[key] ?? [0, -90];
      const lx = Math.max(90, Math.min(window.innerWidth - 90, ax + ox));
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

applyLanguage(currentLang);
renderAllDiagrams();
document.getElementById("lang-toggle")?.addEventListener("click", () => {
  currentLang = currentLang === "fr" ? "en" : "fr";
  const btn = document.getElementById("lang-toggle");
  if (btn) btn.textContent = currentLang === "fr" ? "EN" : "FR";
  applyLanguage(currentLang);
  renderAllDiagrams();
  updateHpcFromSelection();
});

// Cinematic photoreal scroll story replaces the procedural 3D scene.
// init3D() is kept for reference (?scene=3d) while the photo story is reviewed.
if (new URLSearchParams(window.location.search).get("scene") === "3d") init3D();
else initCinema(loader);
void hydrateLiveData();
window.setInterval(() => void hydrateLiveData(), 15000);
