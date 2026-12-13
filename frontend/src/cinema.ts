/**
 * ARGUS-X cinematic scroll layer.
 *
 * Four photoreal keyframes (Higgsfield, see public/cinema/SOURCES.md) are stacked
 * full-screen and driven by one scroll-scrubbed GSAP timeline, so scrolling plays a
 * single continuous "camera move": airliner -> left engine -> through the fan -> HPC.
 * Live data stays in the HTML scenes on top of it.
 */
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import Lenis from "lenis";
import type { LoaderController } from "./loader";

gsap.registerPlugin(ScrollTrigger);

interface Shot {
  id: string;
  file: string;
  alt: string;
  /** focal point the camera pushes toward, in % of the frame */
  focus: [number, number];
}

const SHOTS: Shot[] = [
  { id: "k1", file: "k1_hero", alt: "Avion de ligne type A320 au-dessus des nuages au coucher du soleil", focus: [44, 63] },
  { id: "k2", file: "k2_engine", alt: "Gros plan sur le turboréacteur gauche", focus: [36, 54] },
  { id: "k3", file: "k3_fan", alt: "La soufflante vue de face", focus: [50, 48] },
  { id: "k4", file: "k4_hpc", alt: "Coupe du compresseur haute pression, un étage surligné en rouge", focus: [48, 51] },
];

let hpcGlow: HTMLElement | null = null;

/** Colour of the highlighted HPC stage follows the selected engine's status (one rule, §15.1). */
export function setCinemaHpcStatus(status: "CRITICAL" | "WARNING" | "NORMAL" | null): void {
  if (!hpcGlow) return;
  hpcGlow.dataset.status = (status ?? "NORMAL").toLowerCase();
}

function pickWidth(): number {
  const need = window.innerWidth * Math.min(window.devicePixelRatio || 1, 2);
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

  for (const s of SHOTS) {
    const layer = document.createElement("div");
    layer.className = `cine-shot cine-${s.id}`;
    const img = document.createElement("img");
    img.src = `/cinema/${s.file}_${w}.webp`;
    img.alt = s.alt;
    img.decoding = "async";
    img.draggable = false;
    img.style.transformOrigin = `${s.focus[0]}% ${s.focus[1]}%`;
    layer.appendChild(img);
    if (s.id === "k4") {
      hpcGlow = document.createElement("div");
      hpcGlow.className = "cine-hpc-glow";
      hpcGlow.dataset.status = "normal";
      layer.appendChild(hpcGlow);
    }
    stage.appendChild(layer);
    layers[s.id] = layer;
    imgs.push(img);
  }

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

  // Real loading progress: images decoded / total
  let done = 0;
  const bump = () => {
    done += 1;
    loader.setResourceProgress(done / imgs.length);
    if (done === imgs.length) loader.markSceneReady();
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
  const img = (id: string) => layers[id].querySelector("img")!;

  // Initial state
  gsap.set([layers.k2, layers.k3, layers.k4], { autoAlpha: 0 });
  gsap.set(q(".cine-scrim"), { autoAlpha: 0 });
  gsap.set(q(".cine-flash"), { autoAlpha: 0 });
  gsap.set([barTop, barBot], { scaleY: 0 });

  // Progress map follows the 9 scenes in #story: scene i sits near i/8.
  const tl = gsap.timeline({ defaults: { ease: "none" } });
  const at = (p: number) => p; // timeline duration == 1 == whole story

  if (!reduced) {
    // Shot 1 — hero: slow push toward the left engine
    tl.fromTo(img("k1"), { scale: 1.02, xPercent: 0 }, { scale: 1.5, xPercent: -2, duration: 0.14 }, at(0));
    tl.to([barTop, barBot], { scaleY: 1, duration: 0.08 }, at(0.06));
    // Match cut into shot 2
    tl.to(layers.k1, { autoAlpha: 0, duration: 0.05 }, at(0.09));
    tl.to(layers.k2, { autoAlpha: 1, duration: 0.05 }, at(0.09));
    tl.fromTo(img("k2"), { scale: 1.12 }, { scale: 1.95, duration: 0.16 }, at(0.09));
    // Into the intake -> fan face
    tl.to(layers.k2, { autoAlpha: 0, duration: 0.05 }, at(0.21));
    tl.to(layers.k3, { autoAlpha: 1, duration: 0.05 }, at(0.21));
    tl.fromTo(img("k3"), { scale: 1.3, rotation: 0 }, { scale: 2.5, rotation: -40, duration: 0.14 }, at(0.21));
    // Pass through the blades: a short bloom, then the core
    tl.to(q(".cine-flash"), { autoAlpha: 0.85, duration: 0.025 }, at(0.325));
    tl.set(layers.k3, { autoAlpha: 0 }, at(0.35));
    tl.set(layers.k4, { autoAlpha: 1 }, at(0.35));
    tl.to(q(".cine-flash"), { autoAlpha: 0, duration: 0.04 }, at(0.35));
    tl.fromTo(img("k4"), { scale: 1.14 }, { scale: 1.0, duration: 0.05 }, at(0.35));
    // HPC: push toward the highlighted stage
    tl.to(layers.k4, { scale: 1.3, duration: 0.09, transformOrigin: "48% 51%" }, at(0.4));
    // Data chapters: the core stays as a dimmed, blurred backdrop
    tl.to([barTop, barBot], { scaleY: 0, duration: 0.05 }, at(0.46));
    tl.to(q(".cine-scrim"), { autoAlpha: 1, duration: 0.05 }, at(0.47));
    tl.to(img("k4"), { filter: "blur(6px) saturate(0.85)", duration: 0.05 }, at(0.47));
    // Finale: back to the aircraft
    tl.to(layers.k1, { autoAlpha: 1, duration: 0.06 }, at(0.88));
    tl.set(img("k1"), { scale: 1.08, xPercent: 0 }, at(0.88));
    tl.to(layers.k4, { autoAlpha: 0, duration: 0.06 }, at(0.88));
  } else {
    // Reduced motion: plain cross-fades, no zoom or rotation
    tl.to(layers.k1, { autoAlpha: 0, duration: 0.02 }, at(0.1));
    tl.to(layers.k2, { autoAlpha: 1, duration: 0.02 }, at(0.1));
    tl.to(layers.k2, { autoAlpha: 0, duration: 0.02 }, at(0.22));
    tl.to(layers.k3, { autoAlpha: 1, duration: 0.02 }, at(0.22));
    tl.to(layers.k3, { autoAlpha: 0, duration: 0.02 }, at(0.34));
    tl.to(layers.k4, { autoAlpha: 1, duration: 0.02 }, at(0.34));
    tl.to(q(".cine-scrim"), { autoAlpha: 1, duration: 0.02 }, at(0.47));
  }
  tl.to({}, { duration: 0.0001 }, at(1)); // pin total length to 1

  ScrollTrigger.create({
    trigger: "#story",
    start: "top top",
    end: "bottom bottom",
    scrub: reduced ? true : 0.8,
    animation: tl,
    onUpdate: (self) => {
      const fill = document.getElementById("progress-fill");
      if (fill) fill.style.width = `${(self.progress * 100).toFixed(1)}%`;
    },
  });

  if (!reduced) {
    const lenis = new Lenis({ duration: 1.1, smoothWheel: true });
    lenis.on("scroll", ScrollTrigger.update);
    gsap.ticker.add((t) => lenis.raf(t * 1000));
    gsap.ticker.lagSmoothing(0);
  }
}
