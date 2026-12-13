import "./style.css";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import Lenis from "lenis";

import { applyLanguage, Lang, TRANSLATIONS } from "./i18n";
import { applyPaletteTokens, CyclePalette, resolvePalette } from "./palettes";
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
  recommended_action?: string;
}

const activePalette: CyclePalette = resolvePalette();
applyPaletteTokens(activePalette);

let currentLang: Lang = "fr";
let selectedEngineId = 31;
let grafanaPort = 3000;
let thresholds = { critical: 20, warning: 50, rul_cap: 130 };
let fleetMap = new Map<number, FleetRow>();
let turbofanRig: TurbofanRig | null = null;
let lastDrift: Record<string, unknown> | null = null;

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
    const band = row.rul_low != null && row.rul_high != null
      ? ` (${Math.round(row.rul_low)}–${Math.round(row.rul_high)})`
      : "";
    rulEl.textContent = `${row.predicted_rul.toFixed(1)}${band}`;
  }
  if (stEl) {
    const st = row.status.toUpperCase();
    stEl.textContent =
      st === "CRITICAL" ? dict.statusCritical : st === "WARNING" ? dict.statusWarning : dict.statusNormal;
    stEl.className = `status-chip status-${st.toLowerCase()}`;
  }
  if (actEl) {
    actEl.textContent = row.recommended_action ? `${row.recommended_action} · cycle ${row.cycle}` : `cycle ${row.cycle}`;
  }
}

function renderSparkline(points: Array<{ cycle: number; predicted_rul: number }>): void {
  const svg = document.getElementById("sparkline");
  if (!svg) return;
  if (!points.length) {
    svg.innerHTML = `<text x="180" y="64" fill="${activePalette.muted}" font-size="12" text-anchor="middle">${TRANSLATIONS[currentLang].noData}</text>`;
    return;
  }
  const w = 360;
  const h = 120;
  const pad = 10;
  const minC = points[0].cycle;
  const maxC = Math.max(points[points.length - 1].cycle, minC + 1);
  const maxR = Math.max(thresholds.rul_cap, 130);
  const sx = (c: number) => pad + ((c - minC) / (maxC - minC)) * (w - pad * 2);
  const sy = (r: number) => h - pad - (Math.max(0, Math.min(maxR, r)) / maxR) * (h - pad * 2);
  const yCrit = sy(thresholds.critical);
  const yWarn = sy(thresholds.warning);
  const poly = points.map((p) => `${sx(p.cycle).toFixed(1)},${sy(p.predicted_rul).toFixed(1)}`).join(" ");
  const last = points[points.length - 1];
  const stroke =
    last.predicted_rul < thresholds.critical
      ? activePalette.critical
      : last.predicted_rul < thresholds.warning
      ? activePalette.warning
      : activePalette.data;
  svg.innerHTML = `
    <line x1="${pad}" y1="${yWarn.toFixed(1)}" x2="${w - pad}" y2="${yWarn.toFixed(1)}" stroke="${activePalette.warning}" stroke-opacity="0.4" stroke-dasharray="3 3"/>
    <line x1="${pad}" y1="${yCrit.toFixed(1)}" x2="${w - pad}" y2="${yCrit.toFixed(1)}" stroke="${activePalette.critical}" stroke-opacity="0.65" stroke-dasharray="4 3"/>
    <polyline fill="none" stroke="${stroke}" stroke-width="2.4" points="${poly}"/>
    <circle cx="${sx(last.cycle).toFixed(1)}" cy="${sy(last.predicted_rul).toFixed(1)}" r="4" fill="${stroke}"/>
  `;
}

async function loadEngineHistory(eid: number): Promise<void> {
  try {
    const res = await fetch(`/api/engine/${eid}/history?dataset=test`);
    if (!res.ok) return;
    const data = await res.json();
    renderSparkline(data.points ?? []);
  } catch {
    renderSparkline([]);
  }
}

function renderDriftCard(): void {
  const el = document.getElementById("drift-card");
  if (!el) return;
  const dict = TRANSLATIONS[currentLang];
  if (!lastDrift) {
    el.innerHTML = `<div class="ledger-row"><dt>${dict.driftState}</dt><dd>${dict.noData}</dd></div>`;
    return;
  }
  const detected = Boolean(lastDrift.dataset_drift);
  const nDrifted = Number(lastDrift.n_drifted ?? 0);
  const share = Number(lastDrift.drift_share ?? 0) * 100;
  el.innerHTML = `
    <div class="ledger-row"><dt>${dict.driftState}</dt><dd>${detected ? dict.driftDetected : dict.driftStable}</dd></div>
    <div class="ledger-row"><dt>${dict.driftSensors}</dt><dd>${nDrifted} / 14</dd></div>
    <div class="ledger-row"><dt>${dict.driftShare}</dt><dd>${share.toFixed(1)} %</dd></div>
  `;
}

async function hydrateLiveData(): Promise<void> {
  const pill = document.getElementById("api-status-pill");
  try {
    const [enginesRes, fleetRes, cardRes, driftRes, alertsRes] = await Promise.all([
      fetch("/api/engines?dataset=test"),
      fetch("/api/fleet?dataset=test"),
      fetch("/api/model-card"),
      fetch("/api/drift"),
      fetch("/alerts"),
    ]);
    if (!fleetRes.ok) throw new Error("API unavailable");

    if (pill) {
      pill.textContent = TRANSLATIONS[currentLang].apiOnline;
      pill.className = "status-dot-label ok";
    }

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
      const barsEl = document.getElementById("model-bars");
      const metaEl = document.getElementById("model-meta");
      const items: Array<{ key: string; label: string; rmse: number; cls: string }> = card.comparison ?? [];
      if (barsEl && items.length) {
        const maxV = Math.max(...items.map((x) => x.rmse), 18);
        barsEl.innerHTML = items
          .map((x) => {
            const barCls = x.key === "xgboost" ? "" : x.key === "lstm_v7" ? "attention" : "ref";
            return `
          <div class="bar-row">
            <span>${x.label}</span>
            <div class="bar-track"><div class="bar-fill ${barCls}" style="width:${Math.min(100, (x.rmse / maxV) * 100).toFixed(1)}%"></div></div>
            <strong>${x.rmse.toFixed(2)}</strong>
          </div>`;
          })
          .join("");
      }
      if (metaEl && card.champion) {
        metaEl.textContent = `Champion: ${card.champion.model_type} (${card.champion.registered_model ?? "local"} v${card.champion.version ?? "?"}) · cap ${card.champion.rul_cap}`;
      }
    }

    if (driftRes.ok) {
      lastDrift = await driftRes.json();
      renderDriftCard();
    }

    if (alertsRes.ok) {
      const al = await alertsRes.json();
      const ul = document.getElementById("alerts-list");
      if (ul) {
        const rows = (al.alerts ?? []).slice(0, 3);
        ul.innerHTML = rows.length
          ? rows.map((a: { title?: string }) => `<li>${a.title || "Alert"}</li>`).join("")
          : `<li class="empty">${TRANSLATIONS[currentLang].noAlerts}</li>`;
      }
    }

    updateHpcFromSelection();
    await loadEngineHistory(selectedEngineId);
  } catch {
    if (pill) {
      pill.textContent = TRANSLATIONS[currentLang].apiOffline;
      pill.className = "status-dot-label err";
    }
    renderDriftCard();
    updateHpcFromSelection();
  }
}

function init3D(): void {
  const canvas = document.getElementById("scene-canvas") as HTMLCanvasElement;
  let renderer: THREE.WebGLRenderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
  } catch {
    document.getElementById("webgl-fallback")?.classList.remove("hidden");
    return;
  }

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  renderer.localClippingEnabled = true;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = activePalette.exposure;

  const scene = new THREE.Scene();
  const bgHero = new THREE.Color(activePalette.sceneBgHex);
  const bgCutaway = new THREE.Color(activePalette.sceneCutawayHex);
  const bgLive = bgHero.clone();
  scene.background = bgLive;
  scene.fog = new THREE.FogExp2(activePalette.sceneBgHex, 0.022);

  // Calibrated PMREM environment (dimmed so metallic blades never wash out to white!)
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environment = envTex;
  scene.environmentIntensity = activePalette.mode === "light" ? 0.55 : 0.45;

  // Three-point aerospace studio rig
  const keyLight = new THREE.DirectionalLight(0xf8fafc, activePalette.mode === "light" ? 1.8 : 2.1);
  keyLight.position.set(-5, 8, 9);
  scene.add(keyLight);

  const rimLight = new THREE.DirectionalLight(activePalette.dataHex, 1.15);
  rimLight.position.set(6, 4, -6);
  scene.add(rimLight);

  const fillLight = new THREE.HemisphereLight(0xcbd5e1, 0x1e293b, 0.55);
  scene.add(fillLight);

  const camera = new THREE.PerspectiveCamera(40, window.innerWidth / window.innerHeight, 0.1, 100);
  camera.position.set(-6.8, 2.4, 9.8);

  const clipPlane = new THREE.Plane(new THREE.Vector3(0, 0, -1), 4.2);
  const airplane = buildAirplane(clipPlane);
  scene.add(airplane.root);

  const turbofan = buildTurbofan(airplane.leftNacelleAnchor);
  turbofanRig = turbofan;
  airplane.root.add(turbofan.root);

  const flow = buildTelemetryFlow(airplane.leftNacelleAnchor);
  flow.setColors(activePalette.dataHex, activePalette.driftHex);
  airplane.root.add(flow.root);

  // Selective cutaway annotations (Architects Daughter ONLY for these 4 technical callouts)
  const labelsLayer = document.getElementById("labels-layer")!;
  const labelEls: Record<string, HTMLDivElement> = {};
  for (const key of Object.keys(turbofan.anchors)) {
    const div = document.createElement("div");
    div.className = key === "lblHpc" ? "stage-label hpc" : "stage-label";
    div.dataset.i18n = key;
    div.textContent = TRANSLATIONS[currentLang][key] ?? key;
    labelsLayer.appendChild(div);
    labelEls[key] = div;
  }

  // Smooth CatmullRom camera path — NEVER clips inside nacelle (min clearance >= 1.75 units!)
  const A = airplane.leftNacelleAnchor;
  const camCurve = new THREE.CatmullRomCurve3(
    [
      new THREE.Vector3(-6.8, 2.4, 9.8),                   // Scene 0: hero airliner
      new THREE.Vector3(4.2, 3.0, 9.2),                    // Scene 1: orbit airliner
      new THREE.Vector3(A.x - 0.35, A.y + 0.55, A.z + 2.8),// Scene 2: nacelle cutaway
      new THREE.Vector3(A.x - 0.05, A.y + 0.28, A.z + 1.85),// Scene 3: HPC close-up (outside cowl!)
      new THREE.Vector3(A.x + 0.35, A.y + 0.5, A.z + 2.45),// Scene 4: 14 sensors
      new THREE.Vector3(A.x + 0.25, A.y + 0.95, A.z + 3.25),// Scene 5: 6 pipeline stations
      new THREE.Vector3(A.x - 0.55, A.y + 0.52, A.z + 2.65),// Scene 6: windowing & models
      new THREE.Vector3(A.x + 0.15, A.y + 0.42, A.z + 2.35),// Scene 7: drift distortion
      new THREE.Vector3(A.x - 0.08, A.y + 0.32, A.z + 1.95),// Scene 8: live HPC telemetry
    ],
    false,
    "centripetal"
  );

  const lookCurve = new THREE.CatmullRomCurve3(
    [
      new THREE.Vector3(0.0, 0.0, 0.0),
      new THREE.Vector3(0.0, 0.0, 0.0),
      new THREE.Vector3(A.x, A.y, A.z),
      new THREE.Vector3(A.x - 0.06, A.y, A.z),
      new THREE.Vector3(A.x + 0.05, A.y, A.z),
      new THREE.Vector3(A.x + 0.05, A.y + 0.32, A.z + 0.08),
      new THREE.Vector3(A.x, A.y + 0.05, A.z),
      new THREE.Vector3(A.x, A.y + 0.08, A.z),
      new THREE.Vector3(A.x - 0.06, A.y, A.z),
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
    lenis = new Lenis({ duration: 1.05, smoothWheel: true });
    lenis.on("scroll", ScrollTrigger.update);
  }

  const updateProjection = () => {
    const w = window.innerWidth;
    const h = window.innerHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    // Push 3D subject right of the left-aligned editorial panel on desktop (scroll-built-3d-story rule)
    if (w >= 900) {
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

  function tick(now: number): void {
    requestAnimationFrame(tick);
    if (lenis) lenis.raf(now);
    const dt = Math.min(clock.getDelta(), 0.05);
    const t = clock.getElapsedTime();

    smoothProgress = reduced ? targetProgress : THREE.MathUtils.damp(smoothProgress, targetProgress, 7, dt);
    const p = smoothProgress;

    // Scene lighting & background shift (hero -> cutaway)
    const cutAmt = seg(p, 0.16, 0.28);
    bgLive.copy(bgHero).lerp(bgCutaway, cutAmt);
    if (scene.fog instanceof THREE.FogExp2) scene.fog.color.copy(bgLive);

    // Subtle hero banking only in Scene 0-1
    const bankAmt = 1.0 - seg(p, 0.12, 0.24);
    airplane.root.rotation.z = bankAmt * (0.06 + (reduced ? 0 : Math.sin(t * 0.5) * 0.02));

    // Smooth nacelle cutaway transition (Z slices cleanly past nacelle midline)
    clipPlane.constant = THREE.MathUtils.lerp(4.2, A.z - 0.04, cutAmt);
    (airplane.leftCowlWire.material as THREE.LineBasicMaterial).opacity = cutAmt * 0.22;

    // Rotor spin
    const spinSpeed = reduced ? 0.6 : 3.8;
    for (const g of turbofan.spinningGroups) g.rotation.x = t * spinSpeed;

    // HPC highlight in Scene 3 and Scene 8
    const hpcFocus = Math.max(
      seg(p, 0.28, 0.38) * (1.0 - seg(p, 0.47, 0.55)),
      seg(p, 0.86, 0.94)
    );
    turbofan.setFocusHpc(hpcFocus);

    // Sensor / Pipeline / Drift particle flows ONLY in Scenes 4-7
    const sensorAmt = seg(p, 0.45, 0.52) * (1.0 - seg(p, 0.62, 0.68));
    const pipeAmt = seg(p, 0.58, 0.64) * (1.0 - seg(p, 0.78, 0.84));
    const driftAmt = seg(p, 0.76, 0.82) * (1.0 - seg(p, 0.90, 0.94));
    flow.update(t, sensorAmt, pipeAmt, driftAmt);

    // Evaluate smooth spline camera
    camCurve.getPointAt(clamp01(p), camPos);
    lookCurve.getPointAt(clamp01(p), lookAtPos);
    camera.position.copy(camPos);
    camera.lookAt(lookAtPos);
    renderer.render(scene, camera);

    // Project 3D cutaway labels only in Scenes 2-3
    const labelsOp = seg(p, 0.20, 0.26) * (1.0 - seg(p, 0.44, 0.50));
    for (const [k, obj] of Object.entries(turbofan.anchors)) {
      const el = labelEls[k];
      if (!el) continue;
      if (labelsOp < 0.05) {
        el.style.opacity = "0";
        continue;
      }
      obj.getWorldPosition(proj);
      proj.project(camera);
      const sx = (proj.x * 0.5 + 0.5) * window.innerWidth;
      const sy = (-proj.y * 0.5 + 0.5) * window.innerHeight;
      el.style.left = `${sx.toFixed(1)}px`;
      el.style.top = `${sy.toFixed(1)}px`;
      el.style.opacity = String(labelsOp);
    }
  }
  requestAnimationFrame(tick);
}

applyLanguage(currentLang);
document.getElementById("lang-toggle")?.addEventListener("click", () => {
  currentLang = currentLang === "fr" ? "en" : "fr";
  const btn = document.getElementById("lang-toggle");
  if (btn) btn.textContent = currentLang === "fr" ? "EN" : "FR";
  applyLanguage(currentLang);
  renderDriftCard();
  updateHpcFromSelection();
});

init3D();
void hydrateLiveData();
window.setInterval(() => void hydrateLiveData(), 15000);
