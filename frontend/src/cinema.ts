/**
 * ARGUS-X cinematic scroll layer — "live" photoreal story.
 *
 * Four photoreal keyframes (Higgsfield, see public/cinema/SOURCES.md) are stacked
 * full-screen and driven by one scroll-scrubbed GSAP timeline (airliner -> left engine
 * -> through the fan -> HPC). On top of the photos, the moving parts are alive:
 *  - every visible fan spins (textures cut from the same photo, rotated in circle space),
 *  - the nine HPC rotor rows turn (each row scrolls by exactly one blade pitch, so it loops),
 *  - the monitored HPC stage is tinted by the selected engine's live status,
 *  - a live readout (engine, cycle, RUL, status) is pinned to that stage.
 */
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import Lenis from "lenis";
import type { LoaderController } from "./loader";

gsap.registerPlugin(ScrollTrigger);

const FRAME_ASPECT = 2688 / 1520;

interface Fan {
  shot: string;
  tex: string;
  /** spinner centre and fan-disc radii, as fractions of the photo */
  cx: number; cy: number; rx: number; ry: number;
  /** degrees per second */
  speed: number;
  blur: number;
}

const FANS: Fan[] = [
  { shot: "k1", tex: "fan_k1_left.webp", cx: 0.457, cy: 0.626, rx: 0.042, ry: 0.092, speed: 620, blur: 0.8 },
  { shot: "k1", tex: "fan_k1_right.webp", cx: 0.913, cy: 0.66, rx: 0.035, ry: 0.077, speed: 590, blur: 0.8 },
  { shot: "k2", tex: "fan_k2.webp", cx: 0.358, cy: 0.538, rx: 0.117, ry: 0.28, speed: 330, blur: 1.1 },
  { shot: "k3", tex: "fan_k3_disc.webp", cx: 0.5, cy: 0.493, rx: 0.44, ry: 0.44 * FRAME_ASPECT, speed: 95, blur: 0 },
];

/** HPC rotor rows in k4: x0, x1, y0, y1, blade pitch (fractions of the photo). Row 4 is the monitored stage. */
const ROTORS: Array<[number, number, number, number, number]> = [
  [0.1333, 0.2208, 0.1767, 0.8468, 0.0671],
  [0.2375, 0.3083, 0.2209, 0.81, 0.0586],
  [0.325, 0.3792, 0.2504, 0.7806, 0.0461],
  [0.3917, 0.4417, 0.2651, 0.7658, 0.0368],
  [0.45, 0.51, 0.2798, 0.7437, 0.0375],
  [0.515, 0.5517, 0.3019, 0.729, 0.0283],
  [0.5583, 0.5958, 0.3166, 0.7069, 0.0243],
  [0.6017, 0.6375, 0.3314, 0.6922, 0.0197],
  [0.6433, 0.6767, 0.3535, 0.6701, 0.0145],
];
const MONITORED = 4;

interface Shot { id: string; file: string; alt: string; focus: [number, number]; }
const SHOTS: Shot[] = [
  { id: "k1", file: "k1_hero", alt: "Avion de ligne type A320 au-dessus des nuages au coucher du soleil", focus: [45.7, 62.6] },
  { id: "k2", file: "k2_engine", alt: "Gros plan sur le turboréacteur gauche", focus: [35.8, 53.8] },
  { id: "k3", file: "k3_fan", alt: "La soufflante vue de face", focus: [50, 49.3] },
  { id: "k4", file: "k4_hpc", alt: "Coupe du compresseur haute pression", focus: [48, 51] },
];

export interface CinemaLive {
  engine_id: number;
  cycle: number;
  predicted_rul: number;
  rul_low?: number | null;
  rul_high?: number | null;
  status: string;
}

let rotorTint: HTMLElement | null = null;
let hud: HTMLElement | null = null;

const STATUS_FR: Record<string, string> = { critical: "Critique", warning: "À surveiller", normal: "Sain" };

/** Live data for the monitored HPC stage (same single status rule as the API, §15.1). */
export function setCinemaLive(row: CinemaLive | null): void {
  const st = (row?.status ?? "NORMAL").toLowerCase();
  if (rotorTint) rotorTint.dataset.status = st;
  if (!hud) return;
  hud.dataset.status = st;
  const q = (sel: string) => hud!.querySelector<HTMLElement>(sel)!;
  if (!row) {
    q(".hud-engine").textContent = "—";
    q(".hud-rul").textContent = "--";
    q(".hud-status").textContent = "";
    return;
  }
  q(".hud-engine").textContent = `Moteur ${row.engine_id} · cycle ${row.cycle}`;
  q(".hud-rul").textContent = row.predicted_rul.toFixed(1);
  q(".hud-band").textContent =
    row.rul_low != null && row.rul_high != null ? `intervalle ${Math.round(row.rul_low)}–${Math.round(row.rul_high)}` : "";
  q(".hud-status").textContent = STATUS_FR[st] ?? st;
  hud.classList.remove("hud-tick");
  void hud.offsetWidth;
  hud.classList.add("hud-tick");
}

/** kept for main.ts compatibility */
export function setCinemaHpcStatus(status: "CRITICAL" | "WARNING" | "NORMAL" | null): void {
  if (rotorTint) rotorTint.dataset.status = (status ?? "NORMAL").toLowerCase();
}

function pickWidth(): number {
  const need = Math.max(window.innerWidth, window.innerHeight * FRAME_ASPECT) * Math.min(window.devicePixelRatio || 1, 2);
  return need > 1600 ? 2560 : 1440;
}

export function initCinema(loader: LoaderController): void {
  document.body.classList.add("cinema");
  const stage = document.createElement("div");
  stage.className = "cine-stage";
  stage.setAttribute("aria-hidden", "true");

  const w = pickWidth();
  const imgs: HTMLImageElement[] = [];
  const layers: Record<string, HTMLElement> = {};
  const frames: Record<string, HTMLElement> = {};

  for (const s of SHOTS) {
    const layer = document.createElement("div");
    layer.className = `cine-shot cine-${s.id}`;
    const frame = document.createElement("div");
    frame.className = "cine-frame";
    frame.style.transformOrigin = `${s.focus[0]}% ${s.focus[1]}%`;
    const img = document.createElement("img");
    img.src = `/cinema/${s.file}_${w}.webp`;
    img.alt = "";
    img.decoding = "async";
    img.draggable = false;
    frame.appendChild(img);
    layer.appendChild(frame);
    stage.appendChild(layer);
    layers[s.id] = layer;
    frames[s.id] = frame;
    imgs.push(img);
  }

  // ---- spinning fans ----
  const fanRots: Array<{ el: HTMLElement; fan: Fan; k: number; angle: number }> = [];
  for (const f of FANS) {
    const holder = document.createElement("div");
    holder.className = "cine-fan";
    holder.style.left = `${(f.cx - f.rx) * 100}%`;
    holder.style.top = `${(f.cy - f.ry) * 100}%`;
    holder.style.width = `${f.rx * 200}%`;
    holder.style.height = `${f.ry * 200}%`;
    const rot = document.createElement("div");
    rot.className = "cine-fan-rot";
    rot.style.backgroundImage = `url(/cinema/${f.tex})`;
    if (f.blur) rot.style.filter = `blur(${f.blur}px)`;
    holder.appendChild(rot);
    frames[f.shot].appendChild(holder);
    const k = (f.rx / f.ry) * FRAME_ASPECT; // circle -> ellipse squash
    fanRots.push({ el: rot, fan: f, k, angle: Math.random() * 360 });
    const pre = new Image();
    pre.src = `/cinema/${f.tex}`;
  }

  // ---- HPC rotor rows ----
  const rotorEls: Array<{ outer: HTMLElement; inner: HTMLElement; r: (typeof ROTORS)[number] }> = [];
  ROTORS.forEach((r, i) => {
    const outer = document.createElement("div");
    outer.className = "cine-rotor" + (i === MONITORED ? " is-monitored" : "");
    outer.style.left = `${r[0] * 100}%`;
    outer.style.top = `${r[2] * 100}%`;
    outer.style.width = `${(r[1] - r[0]) * 100}%`;
    outer.style.height = `${(r[3] - r[2]) * 100}%`;
    const inner = document.createElement("div");
    inner.className = "cine-rotor-tex";
    inner.style.backgroundImage = `url(/cinema/k4_hpc_${w}.webp)`;
    outer.appendChild(inner);
    if (i === MONITORED) {
      rotorTint = document.createElement("div");
      rotorTint.className = "cine-rotor-tint";
      rotorTint.dataset.status = "normal";
      outer.appendChild(rotorTint);
    }
    frames.k4.appendChild(outer);
    rotorEls.push({ outer, inner, r });
  });

  // live readout pinned to the monitored stage
  hud = document.createElement("div");
  hud.className = "cine-hud";
  hud.dataset.status = "normal";
  hud.innerHTML = `
    <svg class="hud-leader" viewBox="0 0 100 100" preserveAspectRatio="none"><path d="M0 100 L40 0 L100 0" /></svg>
    <div class="hud-card">
      <div class="hud-live"><i></i>HPC · en direct</div>
      <div class="hud-engine">—</div>
      <div class="hud-rul-row"><span class="hud-rul">--</span><span class="hud-unit">cycles</span></div>
      <div class="hud-band"></div>
      <div class="hud-status"></div>
    </div>`;
  frames.k4.appendChild(hud);

  const layoutRotors = () => {
    const fr = frames.k4.getBoundingClientRect();
    // getBoundingClientRect includes the current scale; divide it out
    const sc = Number(gsap.getProperty(frames.k4, "scale")) || 1;
    const Wf = fr.width / sc;
    const Hf = fr.height / sc;
    for (const { inner, r } of rotorEls) {
      inner.style.backgroundSize = `${Wf}px ${Hf}px`;
      inner.style.backgroundPosition = `${-r[0] * Wf}px ${-r[2] * Hf}px`;
      inner.style.height = `${(r[3] - r[2] + r[4]) * Hf}px`;
      inner.style.setProperty("--pitch", `${-r[4] * Hf}px`);
    }
  };

  for (const cls of ["cine-veil", "cine-scrim", "cine-flash", "cine-vignette", "cine-grain"]) {
    const d = document.createElement("div");
    d.className = cls;
    stage.appendChild(d);
  }
  const barTop = document.createElement("div");
  barTop.className = "cine-bar cine-bar--top";
  const barBot = document.createElement("div");
  barBot.className = "cine-bar cine-bar--bot";
  stage.append(barTop, barBot);
  document.body.prepend(stage);
  layoutRotors();
  window.addEventListener("resize", layoutRotors);

  // Real loading progress: photos decoded / total
  let done = 0;
  const bump = () => {
    done += 1;
    loader.setResourceProgress(done / imgs.length);
    if (done === imgs.length) {
      layoutRotors();
      loader.markSceneReady();
    }
  };
  for (const img of imgs) {
    if (img.complete && img.naturalWidth > 0) bump();
    else {
      img.addEventListener("load", bump, { once: true });
      img.addEventListener("error", bump, { once: true });
    }
  }

  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const q = (sel: string) => stage.querySelector<HTMLElement>(sel)!;

  // ---- live motion: fans + gentle aerial drift ----
  let scrollBoost = 0;
  gsap.ticker.add((time, delta) => {
    const dt = Math.min(delta, 50) / 1000;
    const mult = reduced ? 0.15 : 1 + scrollBoost;
    for (const f of fanRots) {
      if (!layers[f.fan.shot] || Number(gsap.getProperty(layers[f.fan.shot], "opacity")) === 0) continue;
      f.angle = (f.angle + f.fan.speed * mult * dt) % 360;
      f.el.style.transform = `translate(-50%, 0) scaleX(${f.k}) rotate(${f.angle.toFixed(2)}deg)`;
    }
    if (!reduced) {
      const img = frames.k1.querySelector("img")!;
      img.style.transform = `translate(${Math.sin(time * 0.35) * 0.35}%, ${Math.sin(time * 0.6) * 0.45}%) rotate(${Math.sin(time * 0.27) * 0.25}deg)`;
    }
    scrollBoost *= 0.92;
  });

  // Initial state
  gsap.set([layers.k2, layers.k3, layers.k4], { autoAlpha: 0 });
  gsap.set(q(".cine-scrim"), { autoAlpha: 0 });
  gsap.set(q(".cine-flash"), { autoAlpha: 0 });
  gsap.set([barTop, barBot], { scaleY: 0 });
  gsap.set(hud, { autoAlpha: 0 });

  // Progress map follows the 9 scenes in #story: scene i sits near i/8.
  const tl = gsap.timeline({ defaults: { ease: "none" } });
  if (!reduced) {
    tl.fromTo(frames.k1, { scale: 1.02 }, { scale: 1.5, duration: 0.14 }, 0);
    tl.to([barTop, barBot], { scaleY: 1, duration: 0.08 }, 0.06);
    tl.to(layers.k1, { autoAlpha: 0, duration: 0.05 }, 0.09);
    tl.to(layers.k2, { autoAlpha: 1, duration: 0.05 }, 0.09);
    tl.fromTo(frames.k2, { scale: 1.12 }, { scale: 1.95, duration: 0.16 }, 0.09);
    tl.to(layers.k2, { autoAlpha: 0, duration: 0.05 }, 0.21);
    tl.to(layers.k3, { autoAlpha: 1, duration: 0.05 }, 0.21);
    tl.fromTo(frames.k3, { scale: 1.2 }, { scale: 2.0, duration: 0.14 }, 0.21);
    tl.to(q(".cine-flash"), { autoAlpha: 0.85, duration: 0.025 }, 0.325);
    tl.set(layers.k3, { autoAlpha: 0 }, 0.35);
    tl.set(layers.k4, { autoAlpha: 1 }, 0.35);
    tl.to(q(".cine-flash"), { autoAlpha: 0, duration: 0.04 }, 0.35);
    tl.fromTo(frames.k4, { scale: 1.14 }, { scale: 1.0, duration: 0.05 }, 0.35);
    tl.to(hud, { autoAlpha: 1, duration: 0.03 }, 0.38);
    tl.to(frames.k4, { scale: 1.22, duration: 0.08 }, 0.41);
    tl.to([barTop, barBot], { scaleY: 0, duration: 0.05 }, 0.46);
    tl.to(hud, { autoAlpha: 0, duration: 0.03 }, 0.47);
    tl.to(q(".cine-scrim"), { autoAlpha: 1, duration: 0.05 }, 0.47);
    tl.to(frames.k4.querySelector("img"), { filter: "blur(6px) saturate(0.85)", duration: 0.05 }, 0.47);
    tl.to(layers.k1, { autoAlpha: 1, duration: 0.06 }, 0.88);
    tl.set(frames.k1, { scale: 1.08 }, 0.88);
    tl.to(layers.k4, { autoAlpha: 0, duration: 0.06 }, 0.88);
  } else {
    tl.to(layers.k1, { autoAlpha: 0, duration: 0.02 }, 0.1);
    tl.to(layers.k2, { autoAlpha: 1, duration: 0.02 }, 0.1);
    tl.to(layers.k2, { autoAlpha: 0, duration: 0.02 }, 0.22);
    tl.to(layers.k3, { autoAlpha: 1, duration: 0.02 }, 0.22);
    tl.to(layers.k3, { autoAlpha: 0, duration: 0.02 }, 0.34);
    tl.to(layers.k4, { autoAlpha: 1, duration: 0.02 }, 0.34);
    tl.to(hud, { autoAlpha: 1, duration: 0.02 }, 0.36);
    tl.to(hud, { autoAlpha: 0, duration: 0.02 }, 0.47);
    tl.to(q(".cine-scrim"), { autoAlpha: 1, duration: 0.02 }, 0.47);
  }
  tl.to({}, { duration: 0.0001 }, 1);

  ScrollTrigger.create({
    trigger: "#story",
    start: "top top",
    end: "bottom bottom",
    scrub: reduced ? true : 0.8,
    animation: tl,
    onUpdate: (self) => {
      const fill = document.getElementById("progress-fill");
      if (fill) fill.style.width = `${(self.progress * 100).toFixed(1)}%`;
      scrollBoost = Math.min(2.5, scrollBoost + Math.abs(self.getVelocity()) / 4000);
    },
  });

  // header: hide while scrolling down, show when scrolling up
  const topbar = document.querySelector<HTMLElement>(".topbar");
  let lastY = window.scrollY;
  window.addEventListener("scroll", () => {
    const y = window.scrollY;
    if (topbar) topbar.classList.toggle("is-hidden", y > lastY && y > 120);
    lastY = y;
  }, { passive: true });

  if (!reduced) {
    const lenis = new Lenis({ duration: 1.1, smoothWheel: true });
    lenis.on("scroll", ScrollTrigger.update);
    gsap.ticker.add((t) => lenis.raf(t * 1000));
    gsap.ticker.lagSmoothing(0);
  }
}
