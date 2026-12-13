import { PROJECT_NAME, PROJECT_SLOGAN } from "./brand";

export interface LoaderController {
  markFontsReady: () => void;
  markSceneReady: () => void;
  markDataReady: () => void;
  setResourceProgress: (ratio01: number) => void;
}

const SESSION_KEY = "argus_x_loader_seen_v1";
const ARC = 201;

const STEPS: Array<[number, string]> = [
  [0, "Initialisation du jumeau numérique"],
  [30, "Chargement de la flotte — 100 moteurs"],
  [60, "Lecture des 14 capteurs"],
  [85, "Calibration du modèle RUL"],
  [100, "Prêt"],
];

export function initLoader(): LoaderController {
  const loader = document.getElementById("loader");
  const eye = document.getElementById("eye");
  const fan = document.getElementById("fan");
  const arc = document.getElementById("arc");
  const pupil = document.getElementById("pupil");
  const bar = document.getElementById("bar");
  const pctEl = document.getElementById("pct");
  const labelEl = document.getElementById("label");
  const skipBtn = document.getElementById("skip");

  const noop: LoaderController = {
    markFontsReady: () => {},
    markSceneReady: () => {},
    markDataReady: () => {},
    setResourceProgress: () => {},
  };
  if (!loader) return noop;

  const params = new URLSearchParams(window.location.search);
  const hasStill = params.has("still");
  const stillVal = hasStill ? Math.max(0, Math.min(100, Number(params.get("still") || "64"))) : null;
  const forceReplay = params.get("replay") === "1";
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const repeatVisit = !hasStill && !forceReplay && sessionStorage.getItem(SESSION_KEY) === "1";

  if (hasStill) {
    const st = document.createElement("style");
    st.textContent = "#loader, #loader * { animation-delay: -30s !important; transition: none !important; }";
    document.head.appendChild(st);
  }

  // Ensure wordmark & slogan match the single brand constant
  const sloganEl = loader.querySelector<HTMLElement>(".loader-slogan");
  if (sloganEl) sloganEl.textContent = PROJECT_SLOGAN;
  loader.setAttribute("aria-label", `Chargement d'${PROJECT_NAME}`);

  let fontsWeight = 0;
  let sceneWeight = 0;
  let dataWeight = 0;
  let progress = repeatVisit ? 85 : 0;
  let angle = 0;
  let done = false;
  let rafId = 0;

  const renderProgress = (p: number) => {
    progress = Math.min(100, Math.max(progress, p));
    if (bar) bar.style.transform = `scaleX(${progress / 100})`;
    if (pctEl) pctEl.textContent = String(Math.round(progress));
    if (arc) arc.setAttribute("stroke-dasharray", `${(progress / 100) * ARC} ${ARC}`);
    if (labelEl) {
      const current = STEPS.filter((s) => progress >= s[0]).pop() ?? STEPS[0];
      labelEl.textContent = current[1];
    }
    if (progress >= 100 && !done && !hasStill) {
      finish();
    }
  };

  const recompute = () => {
    if (hasStill) return;
    const total = Math.round(fontsWeight * 25 + sceneWeight * 35 + dataWeight * 40);
    renderProgress(repeatVisit ? Math.max(85, total) : total);
  };

  const spin = () => {
    if (done) return;
    if (!reducedMotion && !hasStill) {
      angle += 0.65 + progress * 0.08;
      if (fan) fan.style.transform = `rotate(${angle.toFixed(1)}deg)`;
      rafId = requestAnimationFrame(spin);
    }
  };

  const finish = () => {
    if (done) return;
    done = true;
    try {
      sessionStorage.setItem(SESSION_KEY, "1");
    } catch {
      /* ignore storage errors */
    }
    const blinkDelay = reducedMotion || repeatVisit ? 30 : 220;
    const openDelay = reducedMotion || repeatVisit ? 80 : 620;
    const goneDelay = reducedMotion || repeatVisit ? 480 : 1650;

    window.setTimeout(() => {
      eye?.classList.add("blink");
      pupil?.classList.add("dilate");
    }, blinkDelay);
    window.setTimeout(() => {
      loader.classList.add("is-open");
    }, openDelay);
    window.setTimeout(() => {
      loader.classList.add("is-gone");
      if (rafId) cancelAnimationFrame(rafId);
    }, goneDelay);
  };

  const forceEnter = () => {
    if (hasStill) return;
    renderProgress(100);
    finish();
  };

  skipBtn?.addEventListener("click", forceEnter);
  window.addEventListener("keydown", (e) => {
    if (!done && !hasStill && (e.key === "Enter" || e.key === " " || e.key === "Escape")) {
      e.preventDefault();
      forceEnter();
    }
  });

  if (hasStill && stillVal !== null) {
    renderProgress(stillVal);
    if (fan) fan.style.transform = `rotate(${Math.round(stillVal * 1.4)}deg)`;
    if (stillVal >= 100) {
      pupil?.classList.add("dilate");
    }
    return noop;
  }

  renderProgress(progress);
  spin();

  // Safety timeout: never trap the user if /api/fleet is slow or offline (3s max)
  window.setTimeout(() => {
    if (dataWeight < 1) {
      dataWeight = 1;
      recompute();
    }
  }, 3000);

  // Fonts readiness
  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(() => {
      fontsWeight = 1;
      recompute();
    });
  } else {
    fontsWeight = 1;
  }

  return {
    markFontsReady: () => {
      fontsWeight = 1;
      recompute();
    },
    setResourceProgress: (ratio01: number) => {
      sceneWeight = Math.max(sceneWeight, Math.min(1, ratio01));
      recompute();
    },
    markSceneReady: () => {
      sceneWeight = 1;
      recompute();
    },
    markDataReady: () => {
      dataWeight = 1;
      recompute();
    },
  };
}
