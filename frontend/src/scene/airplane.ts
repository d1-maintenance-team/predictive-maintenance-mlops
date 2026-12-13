import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";

export interface EngineFrame {
  /** turbofan root position (engine axis) */
  anchor: THREE.Vector3;
  /** nacelle outer radius */
  radius: number;
  /** x of the intake lip */
  inletX: number;
}

export interface AirplaneRig {
  root: THREE.Group;
  /** resolves once the GLB is placed, with the measured near-side engine frame */
  ready: Promise<EngineFrame>;
  /** 0 = closed nacelle, 1 = near half of the nacelle cut away */
  setCutaway: (amount: number) => void;
}

// World frame: nose -> -X, up -> +Y, near wing -> +Z (camera side).
// GLB mesh frame (amvlab A320): span = x, nose = +y, up = -z.
const S = 0.0125;

/**
 * Real CC BY 4.0 Airbus A320 model (amvlab/aircraft-models), repainted plain white
 * (no airline livery, no logo). The near-side engine nacelle is measured from the mesh so
 * the procedural turbofan sits exactly inside it; the nacelle is cut open with an
 * intersection of clipping planes that only touches the engine, never the wing or fuselage.
 */
export function buildAirplane(loadingManager?: THREE.LoadingManager): AirplaneRig {
  const root = new THREE.Group();

  // Cut box: a fragment is clipped only where ALL planes are negative (clipIntersection)
  const cutNear = new THREE.Plane(new THREE.Vector3(0, 0, -1), 999); // z > c
  const cutFront = new THREE.Plane(new THREE.Vector3(-1, 0, 0), 0); // x > c
  const cutBack = new THREE.Plane(new THREE.Vector3(1, 0, 0), 0); // x < c
  const cutTop = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0); // y < c
  let frame: EngineFrame | null = null;

  const paintTex = new THREE.TextureLoader(loadingManager).load("/models/a320_paint.jpg");
  paintTex.flipY = false;
  paintTex.colorSpace = THREE.SRGBColorSpace;
  paintTex.anisotropy = 8;

  const paint = new THREE.MeshPhysicalMaterial({
    map: paintTex,
    metalness: 0.05,
    roughness: 0.32,
    clearcoat: 0.8,
    clearcoatRoughness: 0.12,
    side: THREE.FrontSide,
    clippingPlanes: [cutNear, cutFront, cutBack, cutTop],
    clipIntersection: true,
  });
  // inside faces (seen only through the cutaway): bare acoustic-liner grey, not paint
  const liner = new THREE.MeshStandardMaterial({
    color: 0x7d848c,
    metalness: 0.55,
    roughness: 0.55,
    side: THREE.BackSide,
    clippingPlanes: [cutNear, cutFront, cutBack, cutTop],
    clipIntersection: true,
  });

  const ready = new Promise<EngineFrame>((resolve) => {
    new GLTFLoader(loadingManager).load("/models/a320.glb", (gltf) => {
      let src: THREE.Mesh | undefined;
      gltf.scene.traverse((o) => {
        if (!src && (o as THREE.Mesh).isMesh) src = o as THREE.Mesh;
      });
      const geo = src!.geometry.clone();
      const pos = geo.attributes.position as THREE.BufferAttribute;
      const uv = geo.attributes.uv as THREE.BufferAttribute;

      // 1. measure the near engine nacelle in mesh coordinates
      const nb = new THREE.Box3();
      const v = new THREE.Vector3();
      for (let i = 0; i < pos.count; i++) {
        v.fromBufferAttribute(pos, i);
        if (v.x > 140 && v.x < 290 && v.z > 22) nb.expandByPoint(v);
      }
      const c = new THREE.Box3().setFromBufferAttribute(pos).getCenter(new THREE.Vector3());

      // 2. drop the flat painted fan discs at the intakes so the real 3D fan shows through
      const inFan = (i: number) => {
        const u = uv.getX(i);
        const w = uv.getY(i);
        return u > 0.215 && u < 0.465 && w > 0.785 && w < 0.905;
      };
      if (geo.index) {
        const idx = geo.index.array;
        const keep: number[] = [];
        for (let t = 0; t < idx.length; t += 3) {
          if (!(inFan(idx[t]) && inFan(idx[t + 1]) && inFan(idx[t + 2]))) keep.push(idx[t], idx[t + 1], idx[t + 2]);
        }
        geo.setIndex(keep);
      }

      // 3. mesh -> world: X = -y, Y = -z, Z = x (centred, scaled)
      const m = new THREE.Matrix4().set(
        0, -S, 0, S * c.y,
        0, 0, -S, S * c.z,
        S, 0, 0, -S * c.x,
        0, 0, 0, 1
      );
      geo.applyMatrix4(m);
      geo.computeBoundingSphere();
      root.add(new THREE.Mesh(geo, paint), new THREE.Mesh(geo, liner));

      const halfW = (nb.max.x - nb.min.x) / 2;
      const axis = new THREE.Vector3((nb.min.x + nb.max.x) / 2, nb.max.y, nb.max.z - halfW).applyMatrix4(m);
      const radius = halfW * S;
      const inletX = axis.x;
      const anchor = new THREE.Vector3(inletX + 1.9 * radius, axis.y, axis.z);
      frame = { anchor, radius, inletX };

      cutFront.constant = inletX - 0.15;
      cutBack.constant = -(inletX + 4.7 * radius);
      cutTop.constant = -(anchor.y + radius * 0.92);
      resolve(frame);
    });
  });

  return {
    root,
    ready,
    setCutaway(amount: number) {
      if (!frame) return;
      cutNear.constant = frame.anchor.z + 0.02 + (1 - amount) * frame.radius * 1.4;
    },
  };
}
