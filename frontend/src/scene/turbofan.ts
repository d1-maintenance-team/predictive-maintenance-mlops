import * as THREE from "three";

export interface TurbofanRig {
  root: THREE.Group;
  spinningGroups: THREE.Object3D[];
  hpcMesh: THREE.InstancedMesh;
  hpcOutline: THREE.LineSegments;
  otherMaterials: THREE.MeshStandardMaterial[];
  anchors: Record<string, THREE.Object3D>;
  setHpcColor: (hex: number) => void;
  setFocusHpc: (strength: number) => void;
}

function addBladeRow(
  parent: THREE.Object3D,
  x: number,
  radius: number,
  bladeCount: number,
  bladeLen: number,
  bladeWidth: number,
  mat: THREE.Material
): THREE.InstancedMesh {
  const geo = new THREE.BoxGeometry(bladeWidth, bladeLen, 0.022);
  const inst = new THREE.InstancedMesh(geo, mat, bladeCount);
  const dummy = new THREE.Object3D();
  for (let i = 0; i < bladeCount; i++) {
    const a = (i / bladeCount) * Math.PI * 2;
    dummy.position.set(x, Math.cos(a) * radius, Math.sin(a) * radius);
    dummy.rotation.set(a, 0.25, 0);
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

  const fanMat = new THREE.MeshStandardMaterial({ color: 0x94a3b8, metalness: 0.7, roughness: 0.25 });
  const lpcMat = new THREE.MeshStandardMaterial({ color: 0x64748b, metalness: 0.65, roughness: 0.3 });
  const hpcMat = new THREE.MeshStandardMaterial({ color: 0xffffff, metalness: 0.55, roughness: 0.28, emissive: 0x0b2524, emissiveIntensity: 0.35 });
  const combMat = new THREE.MeshStandardMaterial({ color: 0xe8923c, emissive: 0xe86a17, emissiveIntensity: 0.9, roughness: 0.35 });
  const turbMat = new THREE.MeshStandardMaterial({ color: 0x7c8aa0, metalness: 0.7, roughness: 0.3 });
  const shaftMat = new THREE.MeshStandardMaterial({ color: 0x475569, metalness: 0.8, roughness: 0.25 });

  // Central shaft & spinner
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.08, 2.05, 16).rotateZ(Math.PI / 2), shaftMat);
  rotor.add(shaft);

  const spinner = new THREE.Mesh(new THREE.ConeGeometry(0.14, 0.34, 20).rotateZ(Math.PI / 2), fanMat);
  spinner.position.x = -1.08;
  rotor.add(spinner);

  // Fan (22 blades)
  addBladeRow(rotor, -0.9, 0.31, 22, 0.36, 0.06, fanMat);

  // LPC (3 rows)
  for (let i = 0; i < 3; i++) {
    addBladeRow(rotor, -0.66 + i * 0.1, 0.24 - i * 0.012, 18, 0.2, 0.035, lpcMat);
  }

  // HPC (9 rows, radius decreasing towards rear, single InstancedMesh for color control)
  const hpcRows = 9;
  const bladesPerRow = 18;
  const hpcGeo = new THREE.BoxGeometry(0.026, 0.14, 0.018);
  const hpcMesh = new THREE.InstancedMesh(hpcGeo, hpcMat, hpcRows * bladesPerRow);
  const dummy = new THREE.Object3D();
  const initCol = new THREE.Color(0x38b2ac);
  let idx = 0;
  for (let r = 0; r < hpcRows; r++) {
    const x = -0.34 + r * 0.072;
    const rad = 0.205 - r * 0.0085;
    for (let b = 0; b < bladesPerRow; b++) {
      const a = (b / bladesPerRow) * Math.PI * 2 + r * 0.14;
      dummy.position.set(x, Math.cos(a) * rad, Math.sin(a) * rad);
      dummy.rotation.set(a, 0.22, 0);
      dummy.scale.set(1, 1 - r * 0.035, 1);
      dummy.updateMatrix();
      hpcMesh.setMatrixAt(idx, dummy.matrix);
      hpcMesh.setColorAt(idx, initCol);
      idx++;
    }
  }
  hpcMesh.instanceMatrix.needsUpdate = true;
  if (hpcMesh.instanceColor) hpcMesh.instanceColor.needsUpdate = true;
  rotor.add(hpcMesh);

  // Pulsing HPC highlight outline cage
  const hpcCageGeo = new THREE.CylinderGeometry(0.28, 0.22, 0.68, 20, 1, true).rotateZ(Math.PI / 2);
  const hpcOutline = new THREE.LineSegments(
    new THREE.EdgesGeometry(hpcCageGeo, 15),
    new THREE.LineBasicMaterial({ color: 0xe8923c, transparent: true, opacity: 0.0 })
  );
  hpcOutline.position.x = -0.05;
  root.add(hpcOutline);

  // Combustor (emissive orange torus)
  const combustor = new THREE.Mesh(new THREE.TorusGeometry(0.19, 0.055, 14, 28).rotateY(Math.PI / 2), combMat);
  combustor.position.x = 0.4;
  root.add(combustor);

  // HPT (2 rows) & LPT (4 rows)
  for (let i = 0; i < 2; i++) {
    addBladeRow(rotor, 0.56 + i * 0.075, 0.19 + i * 0.015, 16, 0.13, 0.028, turbMat);
  }
  for (let i = 0; i < 4; i++) {
    addBladeRow(rotor, 0.74 + i * 0.08, 0.22 + i * 0.016, 18, 0.17, 0.03, turbMat);
  }

  // Nozzle
  const nozzle = new THREE.Mesh(
    new THREE.CylinderGeometry(0.32, 0.24, 0.32, 24, 1, true).rotateZ(Math.PI / 2),
    shaftMat
  );
  nozzle.position.x = 1.15;
  root.add(nozzle);

  // 3D anchor nodes for projected HTML labels
  const anchors: Record<string, THREE.Object3D> = {};
  const pts: Record<string, [number, number, number]> = {
    lblFan: [-0.9, 0.58, 0],
    lblLpc: [-0.55, -0.45, 0],
    lblHpc: [-0.05, 0.45, 0],
    lblComb: [0.4, -0.42, 0],
    lblTurb: [0.82, 0.48, 0],
    lblNozzle: [1.18, -0.4, 0],
  };
  for (const [k, [x, y, z]] of Object.entries(pts)) {
    const o = new THREE.Object3D();
    o.position.set(x, y, z);
    root.add(o);
    anchors[k] = o;
  }

  const otherMaterials = [fanMat, lpcMat, turbMat, shaftMat];

  return {
    root,
    spinningGroups: [rotor],
    hpcMesh,
    hpcOutline,
    otherMaterials,
    anchors,
    setHpcColor(hex: number) {
      const col = new THREE.Color(hex);
      for (let i = 0; i < hpcMesh.count; i++) hpcMesh.setColorAt(i, col);
      if (hpcMesh.instanceColor) hpcMesh.instanceColor.needsUpdate = true;
      hpcMat.emissive.setHex(hex);
      (hpcOutline.material as THREE.LineBasicMaterial).color.setHex(hex);
    },
    setFocusHpc(strength: number) {
      hpcMat.emissiveIntensity = 0.25 + strength * 0.75;
      for (const m of otherMaterials) {
        m.opacity = 1.0 - strength * 0.55;
        m.transparent = strength > 0.05;
      }
      (hpcOutline.material as THREE.LineBasicMaterial).opacity = strength * 0.85;
    },
  };
}
