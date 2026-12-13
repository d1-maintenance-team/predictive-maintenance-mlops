import * as THREE from "three";

export interface AirplaneRig {
  root: THREE.Group;
  leftNacelleAnchor: THREE.Vector3;
  leftCowl: THREE.Mesh;
  leftCowlLip: THREE.Mesh;
  leftCowlWire: THREE.LineSegments;
}

/**
 * Generates a high-resolution procedural livery texture for an A320-class narrowbody fuselage:
 * - Warm Ivory (#FFF7F2) upper fuselage
 * - Deep Navy (#2F4A72) belly fairing & cheatline
 * - Signal Red (#E3515B) accent stripe
 * - Crisp cabin windows along both sides + 4 passenger doors
 */
function makeFuselageTexture(): THREE.CanvasTexture {
  const w = 1024;
  const h = 512;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d")!;

  // Base warm ivory fuselage paint
  ctx.fillStyle = "#FFF7F2";
  ctx.fillRect(0, 0, w, h);

  // Subtle metallic panel seam lines along fuselage length (V = length in LatheGeometry)
  ctx.strokeStyle = "rgba(47, 74, 114, 0.08)";
  ctx.lineWidth = 1;
  for (let y = 40; y < h - 40; y += 28) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }

  // Note on LatheGeometry UV after rotateZ(-PI/2):
  // v runs from 0 (nose) to 1 (tail). u runs around circumference:
  // u = 0.0 / 1.0 -> +X/+Z side, u = 0.25 -> top (+Y), u = 0.5 -> other side, u = 0.75 -> belly (-Y)
  // Let's paint belly navy around u = 0.68..0.82 (wrapping cleanly)
  ctx.fillStyle = "#2F4A72";
  ctx.fillRect(w * 0.64, h * 0.08, w * 0.22, h * 0.84);

  // Signal red cheatline along both flanks (u ~ 0.12 and u ~ 0.56)
  ctx.fillStyle = "#E3515B";
  ctx.fillRect(w * 0.14, h * 0.12, w * 0.014, h * 0.78);
  ctx.fillRect(w * 0.59, h * 0.12, w * 0.014, h * 0.78);

  // Cabin windows (28 evenly spaced oval windows on port & starboard flanks)
  ctx.fillStyle = "#1E2F4A";
  const drawWindowLine = (uCenter: number) => {
    const cx = w * uCenter;
    for (let i = 0; i < 28; i++) {
      if (i === 13 || i === 14) continue;
      const cy = h * (0.20 + i * 0.021);
      ctx.beginPath();
      ctx.ellipse(cx, cy, 3.2, 2.2, 0, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.strokeStyle = "rgba(47, 74, 114, 0.45)";
    ctx.lineWidth = 1.4;
    for (const dy of [0.16, 0.805]) {
      ctx.strokeRect(cx - 8, h * dy - 4, 16, 8);
    }
  };
  drawWindowLine(0.08);
  drawWindowLine(0.46);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

function makeWingShape(span: number, rootChord: number, tipChord: number, sweep: number): THREE.Shape {
  const s = new THREE.Shape();
  s.moveTo(0, 0);
  s.lineTo(rootChord, 0);
  s.lineTo(sweep + tipChord, span);
  s.lineTo(sweep, span);
  s.closePath();
  return s;
}

/**
 * A320-class narrowbody procedural airliner (proportions: ~37.6 m length, ~3.95 m fuselage diameter,
 * 25° wing sweep, 5° dihedral, sharklet wingtips, underwing pylons, flap-track fairings,
 * cockpit windshield, cabin windows, and ARGUS-X ivory/navy/signal-red livery).
 * Scale: 1 scene unit ≈ 2.4 m (total fuselage length 15.6 units, diameter 1.66 units).
 */
export function buildAirplane(clipPlane: THREE.Plane): AirplaneRig {
  const root = new THREE.Group();

  const fuselageTex = makeFuselageTexture();
  const fuselageMat = new THREE.MeshPhysicalMaterial({
    map: fuselageTex,
    metalness: 0.14,
    roughness: 0.28,
    clearcoat: 0.55,
    clearcoatRoughness: 0.18,
  });

  const wingMat = new THREE.MeshPhysicalMaterial({
    color: 0xe6e8ee,
    metalness: 0.28,
    roughness: 0.32,
    clearcoat: 0.35,
  });

  const navyMat = new THREE.MeshPhysicalMaterial({
    color: 0x2f4a72,
    metalness: 0.22,
    roughness: 0.32,
    clearcoat: 0.4,
  });

  const signalRedMat = new THREE.MeshPhysicalMaterial({
    color: 0xe3515b,
    metalness: 0.18,
    roughness: 0.3,
    clearcoat: 0.45,
  });

  const darkMetalMat = new THREE.MeshStandardMaterial({
    color: 0x24344d,
    metalness: 0.68,
    roughness: 0.32,
  });

  const glassMat = new THREE.MeshPhysicalMaterial({
    color: 0x132033,
    metalness: 0.2,
    roughness: 0.08,
    clearcoat: 1.0,
    clearcoatRoughness: 0.05,
  });

  const lipMat = new THREE.MeshStandardMaterial({
    color: 0xd9dfe8,
    metalness: 0.9,
    roughness: 0.16,
    clippingPlanes: [clipPlane],
  });

  // 1. A320 fuselage profile (nose -7.8 to tail +7.8, radius 0.83 -> 15.6:1.66 ≈ 37.6:3.95)
  const profile: THREE.Vector2[] = [
    new THREE.Vector2(0.0, -7.85),
    new THREE.Vector2(0.18, -7.72),
    new THREE.Vector2(0.42, -7.35),
    new THREE.Vector2(0.66, -6.75),
    new THREE.Vector2(0.79, -5.95),
    new THREE.Vector2(0.83, -4.8),
    new THREE.Vector2(0.83, 3.6),
    new THREE.Vector2(0.74, 4.9),
    new THREE.Vector2(0.55, 6.1),
    new THREE.Vector2(0.32, 7.1),
    new THREE.Vector2(0.13, 7.7),
    new THREE.Vector2(0.0, 7.85),
  ];
  const fuselageGeo = new THREE.LatheGeometry(profile, 48);
  fuselageGeo.rotateZ(-Math.PI / 2);
  const fuselage = new THREE.Mesh(fuselageGeo, fuselageMat);
  root.add(fuselage);

  // Cockpit 6-pane wrap-around windshield
  const cockpitGroup = new THREE.Group();
  for (let i = -2; i <= 2; i++) {
    const pane = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.24, 0.24), glassMat);
    const angle = i * 0.28;
    pane.position.set(-6.52 + Math.abs(i) * 0.14, 0.34 - Math.abs(i) * 0.03, Math.sin(angle) * 0.56);
    pane.rotation.y = -angle * 0.85;
    pane.rotation.z = 0.28;
    cockpitGroup.add(pane);
  }
  root.add(cockpitGroup);

  // Wing-to-body belly fairing
  const fairingGeo = new THREE.CapsuleGeometry(0.46, 3.4, 8, 16);
  fairingGeo.rotateZ(Math.PI / 2);
  const fairing = new THREE.Mesh(fairingGeo, navyMat);
  fairing.scale.set(1, 0.55, 1.38);
  fairing.position.set(-0.2, -0.58, 0);
  root.add(fairing);

  // 2. A320 swept wings (~25° sweep, ~5° dihedral, 14.4 units full wingspan)
  const wingGeo = new THREE.ExtrudeGeometry(makeWingShape(6.7, 2.35, 0.64, 2.85), {
    depth: 0.13,
    bevelEnabled: true,
    bevelThickness: 0.025,
    bevelSize: 0.025,
    bevelSegments: 2,
  });
  wingGeo.rotateX(Math.PI / 2);

  const leftWingGroup = new THREE.Group();
  leftWingGroup.position.set(-1.15, -0.32, 0.58);
  leftWingGroup.rotation.x = -0.088; // ~5 deg dihedral
  const leftWing = new THREE.Mesh(wingGeo, wingMat);
  leftWingGroup.add(leftWing);

  // Upturned A320 Sharklet (Signal Red tip)
  const sharkShape = new THREE.Shape();
  sharkShape.moveTo(0, 0);
  sharkShape.lineTo(0.62, 0);
  sharkShape.lineTo(0.95, 0.78);
  sharkShape.lineTo(0.66, 0.78);
  sharkShape.closePath();
  const sharkGeo = new THREE.ExtrudeGeometry(sharkShape, {
    depth: 0.045,
    bevelEnabled: false,
  });
  const leftShark = new THREE.Mesh(sharkGeo, signalRedMat);
  leftShark.position.set(2.84, 0.02, 6.68);
  leftShark.rotation.x = -0.18;
  leftWingGroup.add(leftShark);

  // 3 underwing flap-track fairings (canoes) per wing
  const canoeGeo = new THREE.CapsuleGeometry(0.06, 0.55, 6, 10);
  canoeGeo.rotateZ(Math.PI / 2);
  for (const [xOff, zOff] of [
    [1.8, 1.75],
    [2.55, 3.35],
    [3.2, 4.9],
  ]) {
    const canoe = new THREE.Mesh(canoeGeo, navyMat);
    canoe.position.set(xOff, -0.14, zOff);
    leftWingGroup.add(canoe);
  }
  root.add(leftWingGroup);

  // Right wing (mirrored)
  const rightWingGroup = leftWingGroup.clone();
  rightWingGroup.scale.z = -1;
  rightWingGroup.position.set(-1.15, -0.32, -0.58);
  rightWingGroup.rotation.x = 0.088;
  root.add(rightWingGroup);

  // 3. Horizontal stabilizer (tailplane)
  const tailGeo = new THREE.ExtrudeGeometry(makeWingShape(2.55, 1.12, 0.38, 1.05), {
    depth: 0.08,
    bevelEnabled: true,
    bevelThickness: 0.015,
    bevelSize: 0.015,
    bevelSegments: 2,
  });
  tailGeo.rotateX(Math.PI / 2);

  const leftTail = new THREE.Mesh(tailGeo, wingMat);
  leftTail.position.set(5.45, 0.18, 0.24);
  leftTail.rotation.x = -0.09;
  root.add(leftTail);

  const rightTail = new THREE.Mesh(tailGeo, wingMat);
  rightTail.scale.z = -1;
  rightTail.position.set(5.45, 0.18, -0.24);
  rightTail.rotation.x = 0.09;
  root.add(rightTail);

  // 4. Vertical stabilizer (A320 tall fin with Navy base + Signal Red dorsal accent)
  const finShape = new THREE.Shape();
  finShape.moveTo(0, 0);
  finShape.lineTo(2.25, 0);
  finShape.lineTo(2.95, 2.55);
  finShape.lineTo(1.92, 2.55);
  finShape.closePath();
  const finGeo = new THREE.ExtrudeGeometry(finShape, {
    depth: 0.11,
    bevelEnabled: true,
    bevelThickness: 0.015,
    bevelSize: 0.015,
    bevelSegments: 2,
  });
  finGeo.translate(0, 0, -0.055);
  const fin = new THREE.Mesh(finGeo, navyMat);
  fin.position.set(4.65, 0.38, 0);
  root.add(fin);

  // Signal-red angled livery slash on tail fin
  const slashShape = new THREE.Shape();
  slashShape.moveTo(0.85, 0.18);
  slashShape.lineTo(1.38, 0.18);
  slashShape.lineTo(2.45, 2.38);
  slashShape.lineTo(2.05, 2.38);
  slashShape.closePath();
  const slashGeo = new THREE.ExtrudeGeometry(slashShape, { depth: 0.135, bevelEnabled: false });
  slashGeo.translate(0, 0, -0.0675);
  const finSlash = new THREE.Mesh(slashGeo, signalRedMat);
  finSlash.position.set(4.65, 0.38, 0);
  root.add(finSlash);

  // 5. Left nacelle (zoom target, cutaway-enabled — matches turbofan.ts exactly) and right nacelle
  const leftAnchor = new THREE.Vector3(-0.35, -0.82, 2.55);
  const cowlProfile: THREE.Vector2[] = [
    new THREE.Vector2(0.55, -1.16),
    new THREE.Vector2(0.59, -0.75),
    new THREE.Vector2(0.57, 0.35),
    new THREE.Vector2(0.49, 1.05),
    new THREE.Vector2(0.45, 1.18),
  ];
  const cowlGeo = new THREE.LatheGeometry(cowlProfile, 40);
  cowlGeo.rotateZ(-Math.PI / 2);

  const leftCowlMat = new THREE.MeshPhysicalMaterial({
    color: 0xf7f2ee,
    metalness: 0.24,
    roughness: 0.26,
    clearcoat: 0.5,
    side: THREE.DoubleSide,
    clippingPlanes: [clipPlane],
  });
  const leftCowl = new THREE.Mesh(cowlGeo, leftCowlMat);
  leftCowl.position.copy(leftAnchor);
  root.add(leftCowl);

  // Polished titanium intake lip ring
  const lipGeo = new THREE.TorusGeometry(0.545, 0.032, 16, 40);
  lipGeo.rotateY(Math.PI / 2);
  const leftCowlLip = new THREE.Mesh(lipGeo, lipMat);
  leftCowlLip.position.set(leftAnchor.x - 1.16, leftAnchor.y, leftAnchor.z);
  root.add(leftCowlLip);

  // Architectural wireframe outline of cutaway cowl
  const leftCowlWire = new THREE.LineSegments(
    new THREE.EdgesGeometry(cowlGeo, 24),
    new THREE.LineBasicMaterial({ color: 0x2f4a72, transparent: true, opacity: 0.0 })
  );
  leftCowlWire.position.copy(leftAnchor);
  root.add(leftCowlWire);

  // Right nacelle (solid with intake lip & dark fan disc)
  const rightCowl = new THREE.Mesh(cowlGeo, fuselageMat);
  rightCowl.position.set(leftAnchor.x, leftAnchor.y, -leftAnchor.z);
  root.add(rightCowl);
  const rightLip = new THREE.Mesh(lipGeo, new THREE.MeshStandardMaterial({ color: 0xd9dfe8, metalness: 0.9, roughness: 0.16 }));
  rightLip.position.set(leftAnchor.x - 1.16, leftAnchor.y, -leftAnchor.z);
  root.add(rightLip);
  const rightFanDisc = new THREE.Mesh(new THREE.CylinderGeometry(0.51, 0.51, 0.08, 32), darkMetalMat);
  rightFanDisc.rotation.z = Math.PI / 2;
  rightFanDisc.position.set(leftAnchor.x - 0.85, leftAnchor.y, -leftAnchor.z);
  root.add(rightFanDisc);

  // Underwing pylons connecting swept wings to nacelles
  const pylonShape = new THREE.Shape();
  pylonShape.moveTo(-0.8, 0.0);
  pylonShape.lineTo(0.85, 0.0);
  pylonShape.lineTo(1.15, 0.56);
  pylonShape.lineTo(-0.35, 0.56);
  pylonShape.closePath();
  const pylonGeo = new THREE.ExtrudeGeometry(pylonShape, { depth: 0.14, bevelEnabled: false });
  pylonGeo.translate(0, 0, -0.07);

  const leftPylon = new THREE.Mesh(pylonGeo, darkMetalMat);
  leftPylon.position.set(leftAnchor.x + 0.1, leftAnchor.y + 0.34, leftAnchor.z);
  root.add(leftPylon);

  const rightPylon = new THREE.Mesh(pylonGeo, darkMetalMat);
  rightPylon.position.set(leftAnchor.x + 0.1, leftAnchor.y + 0.34, -leftAnchor.z);
  root.add(rightPylon);

  // Subtle grounded contact shadow beneath airliner (soft radial alpha canvas, visible in Scene 0-1)
  const shCanvas = document.createElement("canvas");
  shCanvas.width = 256;
  shCanvas.height = 256;
  const sctx = shCanvas.getContext("2d")!;
  const grad = sctx.createRadialGradient(128, 128, 12, 128, 128, 124);
  grad.addColorStop(0, "rgba(47, 74, 114, 0.16)");
  grad.addColorStop(0.6, "rgba(47, 74, 114, 0.06)");
  grad.addColorStop(1, "rgba(47, 74, 114, 0.0)");
  sctx.fillStyle = grad;
  sctx.fillRect(0, 0, 256, 256);
  const shadowPlane = new THREE.Mesh(
    new THREE.PlaneGeometry(18, 16),
    new THREE.MeshBasicMaterial({
      map: new THREE.CanvasTexture(shCanvas),
      transparent: true,
      depthWrite: false,
    })
  );
  shadowPlane.rotation.x = -Math.PI / 2;
  shadowPlane.position.set(0.2, -2.55, 0);
  root.add(shadowPlane);

  return { root, leftNacelleAnchor: leftAnchor, leftCowl, leftCowlLip, leftCowlWire };
}
