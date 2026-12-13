import * as THREE from "three";

export interface TelemetryFlowRig {
  root: THREE.Group;
  setColors: (dataHex: number, driftHex: number) => void;
  update: (t: number, sensorAmt: number, pipeAmt: number, driftAmt: number) => void;
}

export function buildTelemetryFlow(anchor: THREE.Vector3): TelemetryFlowRig {
  const root = new THREE.Group();
  root.position.copy(anchor);

  const colData = new THREE.Color(0x3b9eff);
  const colDrift = new THREE.Color(0xf76b15);
  const colTmp = new THREE.Color();

  // 14 sensor probe pins mounted cleanly around the compressor casing (Scene 4 only)
  const probeGeo = new THREE.SphereGeometry(0.022, 12, 12);
  const probeMat = new THREE.MeshStandardMaterial({
    color: colData,
    emissive: colData,
    emissiveIntensity: 0.7,
    roughness: 0.25,
    metalness: 0.3,
    transparent: true,
    opacity: 0,
  });
  const sensorInst = new THREE.InstancedMesh(probeGeo, probeMat, 14);
  const dummy = new THREE.Object3D();
  for (let i = 0; i < 14; i++) {
    const x = -0.68 + (i / 13) * 1.48;
    const a = i * 1.25;
    dummy.position.set(x, Math.cos(a) * 0.34, Math.sin(a) * 0.34);
    dummy.updateMatrix();
    sensorInst.setMatrixAt(i, dummy.matrix);
  }
  sensorInst.instanceMatrix.needsUpdate = true;
  root.add(sensorInst);

  // 6 machined pipeline stations along an upper arc (Scene 5 only)
  const pipeGroup = new THREE.Group();
  const nodeGeo = new THREE.CylinderGeometry(0.055, 0.055, 0.04, 16);
  const nodeMat = new THREE.MeshStandardMaterial({
    color: colData,
    emissive: colData,
    emissiveIntensity: 0.45,
    metalness: 0.65,
    roughness: 0.25,
    transparent: true,
    opacity: 0,
  });
  const nodes: THREE.Mesh[] = [];
  for (let i = 0; i < 6; i++) {
    const m = new THREE.Mesh(nodeGeo, nodeMat);
    m.position.set(-1.35 + i * 0.56, 0.68 + Math.sin(i * 0.7) * 0.1, 0.18);
    m.rotation.x = Math.PI / 2;
    pipeGroup.add(m);
    nodes.push(m);
  }
  root.add(pipeGroup);

  // Smooth circular InstancedMesh data beads (NO square PointsMaterial!)
  const count = 48;
  const beadGeo = new THREE.SphereGeometry(0.015, 10, 10);
  const beadMat = new THREE.MeshBasicMaterial({ color: colData, transparent: true, opacity: 0 });
  const beads = new THREE.InstancedMesh(beadGeo, beadMat, count);
  const phases = new Float32Array(count);
  const lanes = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    phases[i] = i / count;
    lanes[i] = (i % 4) * (Math.PI * 0.5);
  }
  root.add(beads);

  return {
    root,
    setColors(dataHex: number, driftHex: number) {
      colData.setHex(dataHex);
      colDrift.setHex(driftHex);
      probeMat.color.copy(colData);
      probeMat.emissive.copy(colData);
      nodeMat.color.copy(colData);
      nodeMat.emissive.copy(colData);
    },
    update(t: number, sensorAmt: number, pipeAmt: number, driftAmt: number) {
      const anyFlow = Math.max(sensorAmt, pipeAmt, driftAmt);
      sensorInst.visible = sensorAmt > 0.03;
      pipeGroup.visible = pipeAmt > 0.03;
      beads.visible = anyFlow > 0.03;
      if (!beads.visible && !sensorInst.visible && !pipeGroup.visible) return;

      probeMat.opacity = Math.min(1, sensorAmt);
      nodeMat.opacity = Math.min(1, pipeAmt);
      beadMat.opacity = Math.min(0.92, anyFlow * 0.9);

      colTmp.copy(colData).lerp(colDrift, Math.min(1, driftAmt));
      beadMat.color.copy(colTmp);

      if (beads.visible) {
        for (let i = 0; i < count; i++) {
          const u = (phases[i] + t * 0.24) % 1;
          const x = -1.35 + u * 2.85;
          const baseY = pipeAmt > 0.25 ? 0.68 + Math.sin(u * 4.0) * 0.1 : Math.cos(lanes[i] + u * 4.0) * 0.27;
          const baseZ = pipeAmt > 0.25 ? 0.18 : Math.sin(lanes[i] + u * 4.0) * 0.27;
          const wave = driftAmt * Math.sin(u * 12.0 + t * 5.0 + i) * 0.18;
          dummy.position.set(x, baseY + wave, baseZ);
          dummy.scale.setScalar(1.0);
          dummy.updateMatrix();
          beads.setMatrixAt(i, dummy.matrix);
        }
        beads.instanceMatrix.needsUpdate = true;
      }

      for (let i = 0; i < nodes.length; i++) {
        nodes[i].rotation.z = t * 0.8 + i;
      }
    },
  };
}
