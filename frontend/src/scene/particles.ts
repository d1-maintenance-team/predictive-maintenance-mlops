import * as THREE from "three";

export interface TelemetryFlowRig {
  root: THREE.Group;
  update: (t: number, sensorAmt: number, pipeAmt: number, driftAmt: number) => void;
}

export function buildTelemetryFlow(anchor: THREE.Vector3): TelemetryFlowRig {
  const root = new THREE.Group();
  root.position.copy(anchor);

  // 14 useful sensor indicator dots around the engine core (Scene 4)
  const sensorGroup = new THREE.Group();
  const dotGeo = new THREE.SphereGeometry(0.032, 10, 10);
  const dotMat = new THREE.MeshBasicMaterial({ color: 0x38b2ac, transparent: true, opacity: 0 });
  const sensorInst = new THREE.InstancedMesh(dotGeo, dotMat, 14);
  const dummy = new THREE.Object3D();
  for (let i = 0; i < 14; i++) {
    const x = -0.8 + (i / 13) * 1.75;
    const a = i * 1.15;
    dummy.position.set(x, Math.cos(a) * 0.36, Math.sin(a) * 0.36);
    dummy.updateMatrix();
    sensorInst.setMatrixAt(i, dummy.matrix);
  }
  sensorInst.instanceMatrix.needsUpdate = true;
  sensorGroup.add(sensorInst);
  root.add(sensorGroup);

  // 6 floating pipeline nodes (MQTT -> Node-RED -> Kafka -> FastAPI -> InfluxDB -> Grafana)
  const pipeGroup = new THREE.Group();
  const nodeGeo = new THREE.OctahedronGeometry(0.11, 0);
  const nodeMat = new THREE.MeshStandardMaterial({
    color: 0x38b2ac,
    emissive: 0x164e63,
    emissiveIntensity: 0.7,
    transparent: true,
    opacity: 0,
  });
  const nodes: THREE.Mesh[] = [];
  for (let i = 0; i < 6; i++) {
    const m = new THREE.Mesh(nodeGeo, nodeMat);
    m.position.set(-1.5 + i * 0.65, 0.75 + Math.sin(i * 0.9) * 0.14, 0.35);
    pipeGroup.add(m);
    nodes.push(m);
  }
  root.add(pipeGroup);

  // Streaming particle cloud (90 particles)
  const count = 90;
  const positions = new Float32Array(count * 3);
  const phases = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    phases[i] = Math.random();
    positions[i * 3] = -1.5 + phases[i] * 3.3;
    positions[i * 3 + 1] = (Math.random() - 0.5) * 0.4;
    positions[i * 3 + 2] = (Math.random() - 0.5) * 0.4;
  }
  const pGeo = new THREE.BufferGeometry();
  pGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  const pMat = new THREE.PointsMaterial({ color: 0x38b2ac, size: 0.045, transparent: true, opacity: 0 });
  const points = new THREE.Points(pGeo, pMat);
  root.add(points);

  const colTeal = new THREE.Color(0x38b2ac);
  const colAmber = new THREE.Color(0xe8923c);
  const colTmp = new THREE.Color();

  return {
    root,
    update(t: number, sensorAmt: number, pipeAmt: number, driftAmt: number) {
      dotMat.opacity = Math.max(0, Math.min(1, sensorAmt));
      nodeMat.opacity = Math.max(0, Math.min(1, pipeAmt));
      pMat.opacity = Math.max(sensorAmt, pipeAmt, driftAmt) * 0.9;

      colTmp.copy(colTeal).lerp(colAmber, Math.max(0, Math.min(1, driftAmt)));
      pMat.color.copy(colTmp);

      const posAttr = pGeo.getAttribute("position") as THREE.BufferAttribute;
      for (let i = 0; i < count; i++) {
        const u = (phases[i] + t * 0.22) % 1;
        const x = -1.5 + u * 3.4;
        const baseY = pipeAmt > 0.2 ? 0.75 + Math.sin(u * 5.0) * 0.14 : Math.sin(u * 8 + i) * 0.22;
        const wave = driftAmt * Math.sin(u * 14 + t * 6 + i) * 0.32;
        posAttr.setXYZ(i, x, baseY + wave, 0.35 * pipeAmt + Math.cos(u * 6 + i) * 0.14);
      }
      posAttr.needsUpdate = true;

      for (let i = 0; i < nodes.length; i++) {
        nodes[i].rotation.y = t * 0.9 + i;
      }
    },
  };
}
