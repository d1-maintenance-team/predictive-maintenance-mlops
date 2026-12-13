import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/examples/jsm/libs/meshopt_decoder.module.js";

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
  /** spin the aircraft's own fans (radians) */
  setFanAngle: (angle: number) => void;
}

/*
 * "Airbus A320-200 V2" by Dlourine (Sketchfab), CC BY 4.0 — meshopt-compressed, logo-free.
 * Model frame (after its node transforms): span = x, up = y, nose = +z, length 149 units.
 * World frame here: nose -> -X, up -> +Y, near wing (x > 0) -> +Z.
 */
const LENGTH_WORLD = 16.9;
const MODEL_LENGTH = 149.34;
const S = LENGTH_WORLD / MODEL_LENGTH;

// Engine parts of the model (node names in the GLB), near (x > 0) and far side
const FAN_NEAR = ["Object_116", "Object_110", "Object_114", "Object_108", "Object_68", "Object_69", "Object_70", "Object_72", "Object_120"];
const FAN_FAR = ["Object_207", "Object_205", "Object_195", "Object_203", "Object_197", "Object_198", "Object_199", "Object_201", "Object_209"];
const SPINNER_NEAR = "Object_68";
const SPINNER_FAR = "Object_197";
const NACELLES = "Object_106";
const INLET_LIPS = "Object_104";
const TAIL_FIN = "Object_12";
const SHARKLETS = "Object_211";
const STABILISER = "Object_14";

// ARGUS-X aircraft palette
const NAVY = new THREE.Color("#2F4156");
const TEAL = new THREE.Color("#567C8D");
const BEIGE = new THREE.Color("#F5EFEB");
const WHITE = new THREE.Color("#FAFAF8");
const WING = new THREE.Color("#E3E6E9");

export function buildAirplane(loadingManager?: THREE.LoadingManager): AirplaneRig {
  const root = new THREE.Group();

  // Cut box: a fragment is clipped only where ALL planes are negative (clipIntersection)
  const cutNear = new THREE.Plane(new THREE.Vector3(0, 0, -1), 999); // z > c
  const cutFront = new THREE.Plane(new THREE.Vector3(-1, 0, 0), 0); // x > c
  const cutBack = new THREE.Plane(new THREE.Vector3(1, 0, 0), 0); // x < c
  const cutTop = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0); // y < c
  const planes = [cutNear, cutFront, cutBack, cutTop];
  let frame: EngineFrame | null = null;

  const fanNear = new THREE.Group();
  const fanFar = new THREE.Group();
  const coreParts: THREE.Object3D[] = []; // model's own engine internals, hidden once the cutaway turbofan shows

  const clipped = <T extends THREE.Material>(m: T): T => {
    m.clippingPlanes = planes;
    m.clipIntersection = true;
    return m;
  };

  // Body paint: livery painted from model-space position (the model ships without textures)
  const bodyPaint = clipped(
    new THREE.MeshPhysicalMaterial({ color: 0xffffff, metalness: 0.05, roughness: 0.3, clearcoat: 0.85, clearcoatRoughness: 0.1 })
  );
  bodyPaint.onBeforeCompile = (shader) => {
    shader.uniforms.uWhite = { value: WHITE };
    shader.uniforms.uBeige = { value: BEIGE };
    shader.uniforms.uTeal = { value: TEAL };
    shader.uniforms.uWing = { value: WING };
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\nattribute vec3 rawPos;\nvarying vec3 vRaw;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvRaw = rawPos;");
    shader.fragmentShader = shader.fragmentShader
      .replace(
        "#include <common>",
        "#include <common>\nvarying vec3 vRaw;\nuniform vec3 uWhite, uBeige, uTeal, uWing;"
      )
      .replace(
        "vec4 diffuseColor = vec4( diffuse, opacity );",
        `vec3 paint = uWing;
        float fx = abs(vRaw.x + 0.85);
        if (fx < 8.6) {
          paint = uWhite;
          if (vRaw.y < 9.2) paint = uBeige;
          float cl = smoothstep(11.35, 11.5, vRaw.y) * (1.0 - smoothstep(12.0, 12.15, vRaw.y));
          paint = mix(paint, uTeal, cl * step(52.0, vRaw.z) * step(vRaw.z, 184.0));
        }
        vec4 diffuseColor = vec4( paint, opacity );`
      );
  };
  const navyPaint = clipped(new THREE.MeshPhysicalMaterial({ color: NAVY, metalness: 0.08, roughness: 0.32, clearcoat: 0.8, clearcoatRoughness: 0.12 }));
  const linerMat = clipped(new THREE.MeshStandardMaterial({ color: 0x7d848c, metalness: 0.55, roughness: 0.55, side: THREE.BackSide }));

  const loader = new GLTFLoader(loadingManager);
  loader.setMeshoptDecoder(MeshoptDecoder);

  const ready = new Promise<EngineFrame>((resolve) => {
    loader.load("/models/a320v2.glb", (gltf) => {
      gltf.scene.updateMatrixWorld(true);
      const model = new THREE.Group();
      const byName: Record<string, THREE.Mesh> = {};
      const meshes: THREE.Mesh[] = [];
      gltf.scene.traverse((o) => {
        const m = o as THREE.Mesh;
        if (m.isMesh) meshes.push(m);
      });

      // bake every node transform so geometry is in model space (the space the paint rules use)
      for (const m of meshes) {
        const g = m.geometry.clone();
        // meshopt stores quantized (normalized int) attributes: expand to float before baking transforms
        for (const key of ["position", "normal"]) {
          const a = g.getAttribute(key) as THREE.BufferAttribute | undefined;
          if (!a || a.array instanceof Float32Array) continue;
          const f = new Float32Array(a.count * 3);
          for (let i = 0; i < a.count; i++) {
            f[i * 3] = a.getX(i);
            f[i * 3 + 1] = a.getY(i);
            f[i * 3 + 2] = a.getZ(i);
          }
          g.setAttribute(key, new THREE.BufferAttribute(f, 3));
        }
        g.applyMatrix4(m.matrixWorld);
        g.setAttribute("rawPos", (g.attributes.position as THREE.BufferAttribute).clone());
        const name = m.name || m.parent?.name || "";
        const orig = m.material as THREE.MeshStandardMaterial;
        let mat: THREE.Material;
        if (name === TAIL_FIN || name === NACELLES || name === SHARKLETS) mat = navyPaint;
        else if (orig.name === "material_0") mat = name === STABILISER ? clipped(new THREE.MeshPhysicalMaterial({ color: WING, roughness: 0.35, clearcoat: 0.6 })) : bodyPaint;
        else {
          const c = orig.clone();
          // the original greys read as plastic: give metal parts a little more sheen
          if (c.metalness > 0.2) c.roughness = 0.32;
          mat = clipped(c);
        }
        const mesh = new THREE.Mesh(g, mat);
        mesh.name = name;
        byName[name] = mesh;
        if (FAN_NEAR.includes(name)) fanNear.add(mesh);
        else if (FAN_FAR.includes(name)) fanFar.add(mesh);
        else model.add(mesh);
        if (name === NACELLES) model.add(new THREE.Mesh(g, linerMat));
        // engine internals = non-paint parts inside the nacelle volume
        const bb = new THREE.Box3().setFromBufferAttribute(g.attributes.position as THREE.BufferAttribute);
        const inEngine = bb.min.z > 127 && bb.max.z < 150 && bb.max.y < 8.5 && bb.min.y > -2;
        if (inEngine && orig.name !== "material_0" && name !== INLET_LIPS && !FAN_NEAR.includes(name) && !FAN_FAR.includes(name)) coreParts.push(mesh);
      }

      // fans rotate about their spinner centre on the engine axis (model z)
      const pivotFor = (spinner: THREE.Mesh, group: THREE.Group) => {
        const c = new THREE.Box3().setFromObject(spinner).getCenter(new THREE.Vector3());
        group.children.forEach((ch) => (ch as THREE.Mesh).geometry.translate(-c.x, -c.y, -c.z));
        group.position.copy(c);
        model.add(group);
        return c;
      };
      const axisNear = pivotFor(byName[SPINNER_NEAR], fanNear);
      pivotFor(byName[SPINNER_FAR], fanFar);

      // model -> world: X = -z, Y = y, Z = x (centred, scaled)
      const box = new THREE.Box3().setFromObject(model);
      const c = box.getCenter(new THREE.Vector3());
      const m = new THREE.Matrix4().set(
        0, 0, -S, S * c.z,
        0, S, 0, -S * c.y,
        S, 0, 0, -S * c.x,
        0, 0, 0, 1
      );
      model.matrixAutoUpdate = false;
      model.matrix.copy(m);
      root.add(model);

      // near engine frame, measured from the model
      const nac = new THREE.Box3().setFromObject(byName[NACELLES]);
      const lip = new THREE.Box3().setFromObject(byName[INLET_LIPS]);
      const radiusModel = (nac.max.y - nac.min.y) / 2;
      const axisW = new THREE.Vector3(axisNear.x, axisNear.y, lip.max.z).applyMatrix4(m);
      const radius = radiusModel * S;
      const inletX = axisW.x;
      const anchor = new THREE.Vector3(inletX + 1.9 * radius, axisW.y, axisW.z);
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
      // once open, the detailed cutaway turbofan replaces the model's own near fan and core
      const open = amount > 0.02;
      fanNear.visible = !open;
      for (const p of coreParts) p.visible = !open;
    },
    setFanAngle(angle: number) {
      fanNear.rotation.z = angle;
      fanFar.rotation.z = angle;
    },
  };
}
