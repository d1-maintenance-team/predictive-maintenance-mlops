import "./style.css";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import Lenis from "lenis";

import { applyLanguage, Lang, TRANSLATIONS } from "./i18n";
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

let currentLang: Lang = "fr";
let selectedEngineId = 31;
let grafanaPort = 3000;
let thresholds = { critical: 20, warning: 50, rul_cap: 130 };
let fleetMap = new Map<number, FleetRow>();
let turbofanRig: TurbofanRig | null = null;
let lastDrift: Record<string, unknown> | null = null;

function rulHex(rul: number | null): number {
  if (rul === null) return 0x38b2ac;
  if (rul < thresholds.critical) return 0xe05a47;
  if (rul < thresholds.warning) return 0xe8923c;
  return 0x38b2ac;
}

function updateHpcFromSelection(): void {
  const row = fleetMap.get(selectedEngineId) ?? null;
  const rul = row ? row.predicted_rul : null;
  if (turbofanRig) turbofanRig.setHpcColor(rulHex(rul));

  const rulEl = document.getElementById("live-rul");
  const stEl = document.getElementById("live-status");
  const actEl = document.getElementById("live-action");
  const gLink = document.getElementById("grafana-link") as HTMLAnchorElement | null;
  if (gLink) {
    gLink.href = `http://localhost:${grafanaPort}/d/fleet-health?var-dataset=test&var-engine_id=${selectedEngineId}`;
  }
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
    svg.innerHTML = `<text x="180" y="64" fill="#9aa7ba" font-size="12" text-anchor="middle">${TRANSLATIONS[currentLang].noData}</text>`;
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
  const stroke = last.predicted_rul < thresholds.critical ? "#e05a47" : last.predicted_rul < thresholds.warning ? "#e8923c" : "#38b2ac";
  svg.innerHTML = `
    <rect x="${pad}" y="${yCrit.toFixed(1)}" width="${w - pad * 2}" height="${(h - pad - yCrit).toFixed(1)}" fill="rgba(224,90,71,0.12)"/>
    <rect x="${pad}" y="${yWarn.toFixed(1)}" width="${w - pad * 2}" height="${(yCrit - yWarn).toFixed(1)}" fill="rgba(232,146,60,0.08)"/>
    <line x1="${pad}" y1="${yCrit.toFixed(1)}" x2="${w - pad}" y2="${yCrit.toFixed(1)}" stroke="rgba(224,90,71,0.5)" stroke-dasharray="4 3"/>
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
    el.innerHTML = `<div class="fact"><span class="k">${dict.driftState}</span><span class="v">${dict.noData}</span></div>`;
    return;
  }
  const detected = Boolean(lastDrift.dataset_drift);
  const nDrifted = Number(lastDrift.n_drifted ?? 0);
  const share = Number(lastDrift.drift_share ?? 0) * 100;
  el.innerHTML = `
    <div class="fact"><span class="k">${dict.driftState}</span><span class="v">${detected ? dict.driftDetected : dict.driftStable}</span></div>
    <div class="fact"><span class="k">${dict.driftSensors}</span><span class="v">${nDrifted} / 14</span></div>
    <div class="fact"><span class="k">${dict.driftShare}</span><span class="v">${share.toFixed(1)} %</span></div>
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
      pill.className = "pill pill-ok";
    }

    const fleet = await fleetRes.json();
    if (fleet.thresholds) thresholds = fleet.thresholds;
    if (fleet.grafana_port) grafanaPort = fleet.grafana_port;
    fleetMap = new Map((fleet.engines ?? []).map((r: FleetRow) => [Number(r.engine_id), r]));

    // Populate engine dropdown from full FD001 test list (B7)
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

    // Model card bars (Scene 6)
    if (cardRes.ok) {
      const card = await cardRes.json();
      const barsEl = document.getElementById("model-bars");
      const metaEl = document.getElementById("model-meta");
      const items: Array<{ label: string; rmse: number; cls: string }> = card.comparison ?? [];
      if (barsEl && items.length) {
        const maxV = Math.max(...items.map((x) => x.rmse), 18);
        barsEl.innerHTML = items
          .map(
            (x) => `
          <div class="bar-row">
            <span>${x.label}</span>
            <div class="bar-track"><div class="bar-fill ${x.cls}" style="width:${Math.min(100, (x.rmse / maxV) * 100).toFixed(1)}%"></div></div>
            <strong>${x.rmse.toFixed(2)}</strong>
          </div>`
          )
          .join("");
      }
      if (metaEl && card.champion) {
        metaEl.textContent = `Champion: ${card.champion.model_type} (${card.champion.registered_model ?? "local"} v${card.champion.version ?? "?"}) · cap=${card.champion.rul_cap}`;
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
        const rows = (al.alerts ?? []).slice(0, 4);
        ul.innerHTML = rows.length
          ? rows.map((a: { title?: string; received_at?: string }) => `<li>${a.title || "Alert"}</li>`).join("")
          : `<li class="empty">${TRANSLATIONS[currentLang].noAlerts}</li>`;
      }
    }

    updateHpcFromSelection();
    await loadEngineHistory(selectedEngineId);
  } catch {
    if (pill) {
      pill.textContent = TRANSLATIONS[currentLang].apiOffline;
      pill.className = "pill pill-err";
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
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.localClippingEnabled = true;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0c1016);
  scene.fog = new THREE.FogExp2(0x0c1016, 0.032);

  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;

  const camera = new THREE.PerspectiveCamera(42, window.innerWidth / window.innerHeight, 0.1, 100);
  camera.position.set(-7.5, 2.8, 10.5);

  const keyLight = new THREE.DirectionalLight(0xffffff, 1.4);
  keyLight.position.set(-6, 9, 8);
  scene.add(keyLight);
  scene.add(new THREE.AmbientLight(0x334155, 0.8));

  const clipPlane = new THREE.Plane(new THREE.Vector3(0, 0, -1), 4.0);
  const airplane = buildAirplane(clipPlane);
  scene.add(airplane.root);

  const turbofan = buildTurbofan(airplane.leftNacelleAnchor);
  turbofanRig = turbofan;
  airplane.root.add(turbofan.root);

  const flow = buildTelemetryFlow(airplane.leftNacelleAnchor);
  airplane.root.add(flow.root);

  // Create projected HTML labels for turbofan stages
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

  // Scroll-driven camera & visual state (scenes 0 -> 8)
  const state = {
    camX: -7.5, camY: 2.8, camZ: 10.5,
    lookX: 0.0, lookY: 0.0, lookZ: 0.0,
    bank: 0.08,
    clipZ: 4.0,
    wireOp: 0.0,
    hpcFocus: 0.0,
    labelsOp: 0.0,
    sensorAmt: 0.0,
    pipeAmt: 0.0,
    driftAmt: 0.0,
  };

  const A = airplane.leftNacelleAnchor;
  const tl = gsap.timeline({
    scrollTrigger: {
      trigger: "#story",
      start: "top top",
      end: "bottom bottom",
      scrub: 0.8,
      onUpdate: (self) => {
        const fill = document.getElementById("progress-fill");
        if (fill) fill.style.width = `${(self.progress * 100).toFixed(1)}%`;
      },
    },
  });

  // Scene 1: orbit around aircraft
  tl.to(state, { camX: 4.5, camY: 3.4, camZ: 9.2, bank: -0.05, duration: 1.0 })
    // Scene 2: dolly to left nacelle + slice cowl open
    .to(state, { camX: A.x - 0.1, camY: A.y + 0.55, camZ: A.z + 2.85, lookX: A.x, lookY: A.y, lookZ: A.z, bank: 0, clipZ: A.z - 0.02, wireOp: 0.18, labelsOp: 1, duration: 1.4 })
    // Scene 3: push into HPC
    .to(state, { camX: A.x - 0.08, camY: A.y + 0.18, camZ: A.z + 1.55, lookX: A.x - 0.05, lookY: A.y, lookZ: A.z, hpcFocus: 1.0, labelsOp: 0.35, duration: 1.4 })
    // Scene 4: sensors light up
    .to(state, { camX: A.x + 0.3, camY: A.y + 0.45, camZ: A.z + 2.35, hpcFocus: 0.4, sensorAmt: 1.0, labelsOp: 0.0, duration: 1.0 })
    // Scene 5: pipeline flow
    .to(state, { camX: A.x + 0.2, camY: A.y + 0.95, camZ: A.z + 3.4, lookX: A.x + 0.2, lookY: A.y + 0.55, lookZ: A.z + 0.2, sensorAmt: 0.3, pipeAmt: 1.0, duration: 1.2 })
    // Scene 6: windowing & models
    .to(state, { camX: A.x - 0.5, camY: A.y + 0.55, camZ: A.z + 2.7, lookX: A.x, lookY: A.y + 0.1, lookZ: A.z, pipeAmt: 0.4, duration: 1.1 })
    // Scene 7: amber drift distortion
    .to(state, { camX: A.x + 0.15, camY: A.y + 0.4, camZ: A.z + 2.4, driftAmt: 1.0, pipeAmt: 0.2, duration: 1.0 })
    // Scene 8: back to HPC live close-up
    .to(state, { camX: A.x - 0.12, camY: A.y + 0.22, camZ: A.z + 1.65, lookX: A.x - 0.05, lookY: A.y, lookZ: A.z, driftAmt: 0.0, sensorAmt: 0.0, pipeAmt: 0.0, hpcFocus: 1.0, duration: 1.2 });

  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let lenis: Lenis | null = null;
  if (!reduced) {
    lenis = new Lenis({ duration: 1.1, smoothWheel: true });
    lenis.on("scroll", ScrollTrigger.update);
  }

  window.addEventListener("resize", () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  const proj = new THREE.Vector3();
  const clock = new THREE.Clock();

  function tick(now: number): void {
    requestAnimationFrame(tick);
    if (lenis) lenis.raf(now);
    const t = clock.getElapsedTime();

    airplane.root.rotation.z = state.bank + (reduced ? 0 : Math.sin(t * 0.5) * 0.025);
    clipPlane.constant = state.clipZ;
    (airplane.leftCowlWire.material as THREE.LineBasicMaterial).opacity = state.wireOp;

    for (const g of turbofan.spinningGroups) g.rotation.x = t * 4.2;
    turbofan.setFocusHpc(state.hpcFocus);
    if (state.hpcFocus > 0.2) {
      const pulse = 0.55 + 0.35 * Math.sin(t * 4.0);
      (turbofan.hpcOutline.material as THREE.LineBasicMaterial).opacity = state.hpcFocus * pulse;
    }

    flow.update(t, state.sensorAmt, state.pipeAmt, state.driftAmt);

    camera.position.set(state.camX, state.camY, state.camZ);
    camera.lookAt(state.lookX, state.lookY, state.lookZ);
    renderer.render(scene, camera);

    // Project 3D anchors to HTML stage labels
    for (const [k, obj] of Object.entries(turbofan.anchors)) {
      const el = labelEls[k];
      if (!el) continue;
      if (state.labelsOp < 0.05) {
        el.style.opacity = "0";
        continue;
      }
      obj.getWorldPosition(proj);
      proj.project(camera);
      const sx = (proj.x * 0.5 + 0.5) * window.innerWidth;
      const sy = (-proj.y * 0.5 + 0.5) * window.innerHeight;
      el.style.left = `${sx.toFixed(1)}px`;
      el.style.top = `${sy.toFixed(1)}px`;
      el.style.opacity = String(k === "lblHpc" ? Math.min(1, state.labelsOp + state.hpcFocus * 0.4) : state.labelsOp);
    }
  }
  requestAnimationFrame(tick);
}

// Bootstrap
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
