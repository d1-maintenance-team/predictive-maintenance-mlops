/** Real SVG diagrams in the ARGUS-X §12.2 palette replacing all text arrow chains (§13.5). */

export function renderPipelineDiagram(container: HTMLElement): void {
  container.innerHTML = `
  <svg class="diagram-svg" viewBox="0 0 920 220" role="img" aria-label="Architecture du pipeline temps réel ARGUS-X">
    <defs>
      <marker id="arr-navy" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M0 1 L9 5 L0 9 Z" fill="var(--healthy)"/>
      </marker>
      <marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M0 1 L9 5 L0 9 Z" fill="var(--attention)"/>
      </marker>
    </defs>

    <!-- Main live telemetry backbone -->
    <path id="live-spine" d="M68 72 H852" stroke="var(--border)" stroke-width="3" fill="none"/>
    <path d="M68 72 H852" stroke="var(--healthy)" stroke-width="2" stroke-dasharray="6 6" fill="none" marker-end="url(#arr-navy)"/>

    <!-- Animated live data packets flowing along the real order -->
    <circle r="5" fill="var(--attention)">
      <animateMotion dur="4.2s" repeatCount="indefinite" path="M68 72 H852"/>
    </circle>
    <circle r="4" fill="var(--healthy)">
      <animateMotion dur="4.2s" begin="2.1s" repeatCount="indefinite" path="M68 72 H852"/>
    </circle>

    <!-- 8 pipeline nodes -->
    ${[
      [20, "Capteurs", "FD001"],
      [130, "Mosquitto", "MQTT TLS"],
      [240, "Node-RED", "Validation"],
      [350, "Kafka", "KRaft"],
      [460, "Consumer", "Tri cycle"],
      [570, "FastAPI", "Modèle RUL"],
      [680, "InfluxDB 2", "Séries"],
      [790, "Grafana", "Alertes"],
    ]
      .map(
        ([x, title, sub]) => `
      <g transform="translate(${x}, 42)">
        <rect width="98" height="60" rx="8" fill="var(--surface-alt)" stroke="var(--healthy)" stroke-width="1.5"/>
        <text x="49" y="27" text-anchor="middle" font-size="12" font-weight="700" fill="var(--healthy)">${title}</text>
        <text x="49" y="45" text-anchor="middle" font-size="10.5" fill="var(--heading)">${sub}</text>
      </g>`
      )
      .join("")}

    <!-- MLOps loop: InfluxDB -> Evidently -> MLflow -> FastAPI -->
    <path d="M729 102 V168 H652" stroke="var(--attention)" stroke-width="1.8" fill="none" marker-end="url(#arr-red)"/>
    <path d="M520 168 H344" stroke="var(--attention)" stroke-width="1.8" fill="none" marker-end="url(#arr-red)"/>
    <path d="M274 140 V120 H619 V106" stroke="var(--heading)" stroke-width="1.6" stroke-dasharray="4 4" fill="none" marker-end="url(#arr-navy)"/>

    <g transform="translate(520, 140)">
      <rect width="128" height="54" rx="8" fill="var(--surface)" stroke="var(--attention)" stroke-width="1.5"/>
      <text x="64" y="24" text-anchor="middle" font-size="12" font-weight="700" fill="var(--heading)">Evidently</text>
      <text x="64" y="41" text-anchor="middle" font-size="10.5" fill="var(--healthy)">Dérive Wasserstein</text>
    </g>

    <g transform="translate(210, 140)">
      <rect width="128" height="54" rx="8" fill="var(--surface)" stroke="var(--heading)" stroke-width="1.5"/>
      <text x="64" y="24" text-anchor="middle" font-size="12" font-weight="700" fill="var(--heading)">MLflow 3.18</text>
      <text x="64" y="41" text-anchor="middle" font-size="10.5" fill="var(--healthy)">@production</text>
    </g>
  </svg>`;
}

export function renderDriftDiagram(
  container: HTMLElement,
  drift: { dataset_drift?: number | boolean; n_drifted?: number; drift_share?: number; promoted?: number } | null
): void {
  const detected = Boolean(drift?.dataset_drift);
  const nDrifted = Number(drift?.n_drifted ?? 0);
  const sharePct = (Number(drift?.drift_share ?? 0) * 100).toFixed(1);
  const gateText = detected ? "Dérive ≥ 30 %" : "Stable (< 30 %)";
  const gateCol = detected ? "var(--attention)" : "var(--healthy)";
  const promoText = drift?.promoted ? "Promu" : "Champion conservé";

  container.innerHTML = `
  <svg class="diagram-svg" viewBox="0 0 880 210" role="img" aria-label="Boucle de détection de dérive et réentraînement">
    <defs>
      <marker id="d-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M0 1 L9 5 L0 9 Z" fill="var(--healthy)"/>
      </marker>
    </defs>

    <!-- 1. Reference vs Live distribution chart (illustrative curve + real /api/drift values) -->
    <g transform="translate(12, 16)">
      <rect width="236" height="168" rx="10" fill="var(--surface-alt)" stroke="var(--border)" stroke-width="1.5"/>
      <text x="14" y="24" font-size="11.5" font-weight="700" fill="var(--healthy)">1. Référence vs Direct (exemple)</text>
      <path d="M24 128 Q68 38 112 128" fill="rgba(47,74,114,0.16)" stroke="var(--healthy)" stroke-width="2"/>
      <path d="M${detected ? 88 : 34} 128 Q${detected ? 142 : 78} 44 ${detected ? 196 : 122} 128" fill="rgba(227,81,91,0.18)" stroke="var(--attention)" stroke-width="2"/>
      <line x1="126" y1="36" x2="126" y2="132" stroke="var(--heading)" stroke-dasharray="4 3" stroke-width="1.4"/>
      <text x="132" y="50" font-size="9.5" fill="var(--heading)">seuil 0.8</text>
      <text x="14" y="152" font-size="11" font-weight="600" fill="${gateCol}">${nDrifted}/14 capteurs · ${sharePct} %</text>
    </g>

    <path d="M250 100 H290" stroke="var(--healthy)" stroke-width="1.8" marker-end="url(#d-arr)"/>

    <!-- 2. Decision Gate -->
    <g transform="translate(296, 46)">
      <polygon points="84,0 168,54 84,108 0,54" fill="var(--surface)" stroke="${gateCol}" stroke-width="2"/>
      <text x="84" y="49" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--heading)">2. Porte</text>
      <text x="84" y="67" text-anchor="middle" font-size="10.5" fill="${gateCol}">${gateText}</text>
    </g>

    <path d="M466 100 H506" stroke="var(--healthy)" stroke-width="1.8" marker-end="url(#d-arr)"/>

    <!-- 3. MLflow Registration -->
    <g transform="translate(512, 54)">
      <rect width="154" height="92" rx="10" fill="var(--surface-alt)" stroke="var(--healthy)" stroke-width="1.5"/>
      <text x="77" y="34" text-anchor="middle" font-size="12" font-weight="700" fill="var(--healthy)">3. MLflow</text>
      <text x="77" y="54" text-anchor="middle" font-size="10.5" fill="var(--heading)">Candidat versionné</text>
      <text x="77" y="72" text-anchor="middle" font-size="10" fill="var(--muted)">CV propre + dérive</text>
    </g>

    <path d="M668 100 H706" stroke="var(--healthy)" stroke-width="1.8" marker-end="url(#d-arr)"/>

    <!-- 4. Champion Swap -->
    <g transform="translate(712, 54)">
      <rect width="154" height="92" rx="10" fill="var(--surface)" stroke="var(--attention)" stroke-width="1.8"/>
      <text x="77" y="34" text-anchor="middle" font-size="12" font-weight="700" fill="var(--heading)">4. @production</text>
      <text x="77" y="54" text-anchor="middle" font-size="10.5" fill="var(--attention)">${promoText}</text>
      <text x="77" y="72" text-anchor="middle" font-size="10" fill="var(--healthy)">POST /reload</text>
    </g>
  </svg>`;
}

export function renderModelChart(
  container: HTMLElement,
  items: Array<{ key: string; label: string; rmse: number }>
): void {
  if (!items.length) {
    container.innerHTML = "";
    return;
  }
  const maxV = Math.max(...items.map((x) => x.rmse), 18);
  const rowH = 42;
  const h = items.length * rowH + 26;
  const barX = 185;
  const barMaxW = 360;

  const rows = items
    .map((item, i) => {
      const y = 14 + i * rowH;
      const w = Math.max(8, (item.rmse / maxV) * barMaxW);
      const fill =
        item.key === "xgboost"
          ? "var(--healthy)"
          : item.key === "lstm_v7"
          ? "var(--attention)"
          : "var(--border)";
      const txtCol = item.key === "lstm_v7" ? "var(--heading)" : "var(--healthy)";
      return `
      <g transform="translate(0, ${y})">
        <text x="0" y="20" font-size="13" font-weight="${item.key.startsWith("published") ? 500 : 700}" fill="${txtCol}">${item.label}</text>
        <rect x="${barX}" y="7" width="${barMaxW}" height="16" rx="4" fill="var(--surface)"/>
        <rect x="${barX}" y="7" width="${w.toFixed(1)}" height="16" rx="4" fill="${fill}"/>
        <text x="${(barX + w + 10).toFixed(1)}" y="20" font-size="13" font-weight="700" fill="${txtCol}">${item.rmse.toFixed(2)}</text>
      </g>`;
    })
    .join("");

  container.innerHTML = `
  <svg class="diagram-svg" viewBox="0 0 620 ${h}" role="img" aria-label="Comparaison RMSE officielle FD001">
    ${rows}
    <text x="${barX}" y="${h - 4}" font-size="10.5" fill="var(--muted)">RMSE officielle FD001 (cycles — plus bas = meilleur)</text>
  </svg>`;
}
