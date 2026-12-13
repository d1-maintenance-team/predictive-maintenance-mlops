import * as THREE from "three";

export interface TurbofanRig {
  root: THREE.Group;
  spinningGroups: THREE.Object3D[];
  hpcMesh: THREE.InstancedMesh;
  hpcRingFront: THREE.Mesh;
  hpcRingRear: THREE.Mesh;
  otherMaterials: THREE.MeshStandardMaterial[];
  anchors: Record<string, THREE.Object3D>;
  setHpcColor: (hex: number) => void;
  setFocusHpc: (strength: number) => void;
}

/** Build a cambered, tapered aerofoil blade geometry (NOT a raw box). */
function makeAerofoilGeometry(chord: number, span: number, thickness: number): THREE.ExtrudeGeometry {
  const s = new THREE.Shape();
  s.moveTo(-chord * 0.5, 0);
  s.quadraticCurveTo(-chord * 0.12, thickness * 1.15, chord * 0.5, 0.002);
  s.quadraticCurveTo(0, -thickness * 0.45, -chord * 0.5, 0);

  const geo = new THREE.ExtrudeGeometry(s, {
    depth: span,
    steps: 4,
    bevelEnabled: true,
    bevelThickness: 0,
    bevelSize: 0,
    bevelOffset: 0,
    bevelSegments: 1,
  });

  // Taper chord & twist aerofoil along span (Z -> Y)
  const pos = geo.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i); // 0..span
    const frac = span > 0 ? z / span : 0;
    const taper = 1.0 - frac * 0.28;
    const twist = frac * 0.48;
    const tx = x * taper;
    const ty = y * (1.0 - frac * 0.35);
    const rx = tx * Math.cos(twist) - ty * Math.sin(twist);
    const ry = tx * Math.sin(twist) + ty * Math.cos(twist);
    // Map blade span along +Y
    pos.setXYZ(i, rx, z, ry);
  }
  geo.computeVertexNormals();
  return geo;
}

function addAerofoilRow(
  parent: THREE.Object3D,
  x: number,
  hubRadius: number,
  bladeCount: number,
  chord: number,
  span: number,
  thickness: number,
  pitch: number,
  mat: THREE.Material
): THREE.InstancedMesh {
  const geo = makeAerofoilGeometry(chord, span, thickness);
  const inst = new THREE.InstancedMesh(geo, mat, bladeCount);
  const dummy = new THREE.Object3D();
  for (let i = 0; i < bladeCount; i++) {
    const a = (i / bladeCount) * Math.PI * 2;
    dummy.position.set(x, Math.cos(a) * hubRadius, Math.sin(a) * hubRadius);
    dummy.rotation.set(a, pitch, 0);
    dummy.updateMatrix();
    inst.setMatrixAt(i, dummy.matrix);
  }
  inst.instanceMatrix.needsUpdate = true;
  parent.add(inst);
  return inst;
}

export function buildTurbofan(anchor: THREE.Vector3): TurbofanRig {
  const root = new THREE.Group();
  root.position.copy(anchor);

  const rotor = new THREE.Group();
  root.add(rotor);

  // Calibrated PBR metallic alloys (no blown-out white)
  const fanMat = new THREE.MeshStandardMaterial({ color: 0xc3c8ce, metalness: 0.92, roughness: 0.3 }); // titanium
  const titaniumMat = new THREE.MeshStandardMaterial({ color: 0xd4d7db, metalness: 0.9, roughness: 0.22 });
  const lpcMat = new THREE.MeshStandardMaterial({ color: 0xb4b9bf, metalness: 0.9, roughness: 0.32 });
  const hpcMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    metalness: 0.82,
    roughness: 0.22,
    emissive: 0x111827,
    emissiveIntensity: 0.28,
  });
  const shroudMat = new THREE.MeshStandardMaterial({ color: 0x5d636a, metalness: 0.8, roughness: 0.45 });
  const flameCanMat = new THREE.MeshStandardMaterial({
    color: 0xb4532a,
    metalness: 0.35,
    roughness: 0.45,
    emissive: 0xd95f1e,
    emissiveIntensity: 0.75,
  });
  const turbMat = new THREE.MeshStandardMaterial({ color: 0x8a7a6a, metalness: 0.85, roughness: 0.42 }); // heat-tinted nickel alloy
  const shaftMat = new THREE.MeshStandardMaterial({ color: 0x8e949b, metalness: 0.9, roughness: 0.3 });

  // Central rotor drum & stepped hub
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.095, 0.11, 2.02, 24).rotateZ(Math.PI / 2), shaftMat);
  rotor.add(shaft);

  // Spinner cone
  const spinner = new THREE.Mesh(new THREE.ConeGeometry(0.155, 0.36, 28).rotateZ(Math.PI / 2), titaniumMat);
  spinner.position.x = -1.06;
  rotor.add(spinner);

  // Fan (22 twisted wide-chord aerofoil blades)
  addAerofoilRow(rotor, -0.88, 0.145, 22, 0.135, 0.36, 0.018, 0.36, fanMat);

  // LPC (3 booster stages)
  for (let i = 0; i < 3; i++) {
    addAerofoilRow(rotor, -0.66 + i * 0.095, 0.13, 20, 0.062, 0.21 - i * 0.014, 0.01, 0.28, lpcMat);
  }

  // HPC (9 tapered aerofoil stages in a single InstancedMesh for live RUL color control)
  const hpcRows = 9;
  const bladesPerRow = 22;
  const hpcBladeGeo = makeAerofoilGeometry(0.044, 0.145, 0.008);
  const hpcMesh = new THREE.InstancedMesh(hpcBladeGeo, hpcMat, hpcRows * bladesPerRow);
  const dummy = new THREE.Object3D();
  const initCol = new THREE.Color(0x94a3b8);
  let idx = 0;
  for (let r = 0; r < hpcRows; r++) {
    const x = -0.35 + r * 0.072;
    const hubR = 0.125 + r * 0.004;
    const spanScale = 1.0 - r * 0.055;
    for (let b = 0; b < bladesPerRow; b++) {
      const a = (b / bladesPerRow) * Math.PI * 2 + r * 0.17;
      dummy.position.set(x, Math.cos(a) * hubR, Math.sin(a) * hubR);
      dummy.rotation.set(a, 0.26, 0);
      dummy.scale.set(1.0 - r * 0.025, spanScale, 1.0);
      dummy.updateMatrix();
      hpcMesh.setMatrixAt(idx, dummy.matrix);
      hpcMesh.setColorAt(idx, initCol);
      idx++;
    }
  }
  hpcMesh.instanceMatrix.needsUpdate = true;
  if (hpcMesh.instanceColor) hpcMesh.instanceColor.needsUpdate = true;
  rotor.add(hpcMesh);

  // Precision machined HPC caliper boundary rings (front & rear of HPC zone)
  const ringMat = new THREE.MeshStandardMaterial({
    color: 0xe5484d,
    emissive: 0xe5484d,
    emissiveIntensity: 0.45,
    metalness: 0.4,
    roughness: 0.3,
    transparent: true,
    opacity: 0.0,
  });
  const hpcRingFront = new THREE.Mesh(new THREE.TorusGeometry(0.285, 0.008, 10, 40).rotateY(Math.PI / 2), ringMat);
  hpcRingFront.position.x = -0.38;
  root.add(hpcRingFront);
  const hpcRingRear = new THREE.Mesh(new THREE.TorusGeometry(0.24, 0.008, 10, 40).rotateY(Math.PI / 2), ringMat);
  hpcRingRear.position.x = 0.26;
  root.add(hpcRingRear);

  // Can-annular combustor: dark perforated outer liner + 12 discrete flame cans
  const combLiner = new THREE.Mesh(
    new THREE.CylinderGeometry(0.245, 0.245, 0.26, 28, 1, true).rotateZ(Math.PI / 2),
    shroudMat
  );
  combLiner.position.x = 0.41;
  root.add(combLiner);

  const canGeo = new THREE.CylinderGeometry(0.032, 0.026, 0.22, 12).rotateZ(Math.PI / 2);
  const flameCans = new THREE.InstancedMesh(canGeo, flameCanMat, 12);
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2;
    dummy.position.set(0.41, Math.cos(a) * 0.175, Math.sin(a) * 0.175);
    dummy.rotation.set(0, 0, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    flameCans.setMatrixAt(i, dummy.matrix);
  }
  flameCans.instanceMatrix.needsUpdate = true;
  root.add(flameCans);

  // HPT (2 stages) & LPT (4 stages)
  for (let i = 0; i < 2; i++) {
    addAerofoilRow(rotor, 0.59 + i * 0.072, 0.125, 18, 0.048, 0.125 + i * 0.012, 0.009, -0.3, turbMat);
  }
  for (let i = 0; i < 4; i++) {
    addAerofoilRow(rotor, 0.76 + i * 0.078, 0.125, 20, 0.055, 0.155 + i * 0.018, 0.009, -0.32, turbMat);
  }

  // Convergent exhaust nozzle + inner plug cone
  const nozzle = new THREE.Mesh(
    new THREE.CylinderGeometry(0.32, 0.23, 0.34, 32, 1, true).rotateZ(Math.PI / 2),
    shroudMat
  );
  nozzle.position.x = 1.16;
  root.add(nozzle);

  const exhaustPlug = new THREE.Mesh(new THREE.ConeGeometry(0.11, 0.38, 24).rotateZ(-Math.PI / 2), titaniumMat);
  exhaustPlug.position.x = 1.24;
  root.add(exhaustPlug);

  // 3D anchor nodes for selective cutaway annotations
  const anchors: Record<string, THREE.Object3D> = {};
  const pts: Record<string, [number, number, number]> = {
    lblFan: [-0.88, 0.56, 0],
    lblHpc: [-0.06, 0.42, 0],
    lblComb: [0.41, -0.38, 0],
    lblTurb: [0.88, 0.44, 0],
  };
  for (const [k, [x, y, z]] of Object.entries(pts)) {
    const o = new THREE.Object3D();
    o.position.set(x, y, z);
    root.add(o);
    anchors[k] = o;
  }

  const otherMaterials = [fanMat, titaniumMat, lpcMat, turbMat, shaftMat];

  return {
    root,
    spinningGroups: [rotor],
    hpcMesh,
    hpcRingFront,
    hpcRingRear,
    otherMaterials,
    anchors,
    setHpcColor(hex: number) {
      // status tint over bare compressor steel, not a flat paint colour
      const col = new THREE.Color(0xc9ced4).lerp(new THREE.Color(hex), 0.6);
      for (let i = 0; i < hpcMesh.count; i++) hpcMesh.setColorAt(i, col);
      if (hpcMesh.instanceColor) hpcMesh.instanceColor.needsUpdate = true;
      hpcMat.emissive.setHex(hex).multiplyScalar(0.35);
      ringMat.color.setHex(hex);
      ringMat.emissive.setHex(hex);
    },
    setFocusHpc(strength: number) {
      hpcMat.emissiveIntensity = 0.18 + strength * 0.52;
      for (const m of otherMaterials) {
        m.opacity = 1.0 - strength * 0.45;
        m.transparent = strength > 0.05;
      }
      ringMat.opacity = strength * 0.9;
    },
  };
}
