import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";

export interface AirplaneRig {
  root: THREE.Group;
  leftNacelleAnchor: THREE.Vector3;
  leftCowl: THREE.Mesh;
  leftCowlLip: THREE.Mesh;
  leftCowlWire: THREE.LineSegments;
  glbLoaded: Promise<boolean>;
}

/**
 * Loads the real CC BY 4.0 Airbus A320 3D model (`/models/a320.glb` from amvlab/aircraft-models,
 * logo-free variant), repaints/tints it into the ARGUS-X warm-ivory palette, and aligns its
 * left underwing engine nacelle directly with the procedural PBR turbofan cutaway anchor.
 */
export function buildAirplane(
  clipPlane: THREE.Plane,
  loadingManager?: THREE.LoadingManager
): AirplaneRig {
  const root = new THREE.Group();

  // Left nacelle anchor aligned with the real A320 GLB left underwing engine
  const leftAnchor = new THREE.Vector3(-0.35, -0.82, 2.35);

  // Subtle grounded contact shadow beneath airliner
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

  // Cutaway cowl wireframe + polished titanium intake lip aligned at leftAnchor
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
    color: 0xfff7f2,
    metalness: 0.22,
    roughness: 0.28,
    clearcoat: 0.45,
    side: THREE.DoubleSide,
    clippingPlanes: [clipPlane],
    transparent: true,
    opacity: 0.0, // Hidden while GLB nacelle is intact; wireframe appears on cutaway
  });
  const leftCowl = new THREE.Mesh(cowlGeo, leftCowlMat);
  leftCowl.position.copy(leftAnchor);
  root.add(leftCowl);

  const lipGeo = new THREE.TorusGeometry(0.545, 0.028, 16, 40);
  lipGeo.rotateY(Math.PI / 2);
  const lipMat = new THREE.MeshStandardMaterial({
    color: 0xd9dfe8,
    metalness: 0.9,
    roughness: 0.16,
    clippingPlanes: [clipPlane],
  });
  const leftCowlLip = new THREE.Mesh(lipGeo, lipMat);
  leftCowlLip.position.set(leftAnchor.x - 1.16, leftAnchor.y, leftAnchor.z);
  root.add(leftCowlLip);

  const leftCowlWire = new THREE.LineSegments(
    new THREE.EdgesGeometry(cowlGeo, 24),
    new THREE.LineBasicMaterial({ color: 0x2f4a72, transparent: true, opacity: 0.0 })
  );
  leftCowlWire.position.copy(leftAnchor);
  root.add(leftCowlWire);

  // Load real CC BY 4.0 Airbus A320 GLB (logo-free)
  const loader = new GLTFLoader(loadingManager);
  const glbLoaded = new Promise<boolean>((resolve) => {
    loader.load(
      "/models/a320.glb",
      (gltf) => {
        const model = gltf.scene;
        // Orient GLB right-side up with Nose=-X (left), Tail=+X (right), Up=+Y, Wings=±Z
        model.rotation.set(-Math.PI / 2, 0, 0);
        const wrapper = new THREE.Group();
        wrapper.rotation.set(0, Math.PI / 2, 0);
        wrapper.add(model);
        wrapper.updateMatrixWorld(true);

        // Compute true world bounding box (respecting any internal GLB node scale!)
        const box = new THREE.Box3().setFromObject(wrapper);
        const size = box.getSize(new THREE.Vector3());
        const center = box.getCenter(new THREE.Vector3());
        const maxDim = Math.max(size.x, size.y, size.z) || 1;
        const scale = 15.6 / maxDim;

        const pivot = new THREE.Group();
        wrapper.position.sub(center);
        pivot.add(wrapper);
        pivot.scale.setScalar(scale);
        // Align left underwing nacelle center onto leftAnchor (-0.35, -0.82, 2.35)
        pivot.position.set(0.55, -0.15, 0.0);

        // Apply ARGUS-X warm-ivory metallic clearcoat & cutaway clip plane
        model.traverse((obj) => {
          if (obj instanceof THREE.Mesh) {
            const orig = obj.material as THREE.MeshStandardMaterial;
            const mat = new THREE.MeshPhysicalMaterial({
              map: orig?.map ?? null,
              color: new THREE.Color(0xfff7f2),
              metalness: 0.16,
              roughness: 0.34,
              clearcoat: 0.45,
              clearcoatRoughness: 0.22,
              side: THREE.DoubleSide,
              clippingPlanes: [clipPlane],
            });
            obj.material = mat;
          }
        });

        root.add(pivot);
        resolve(true);
      },
      undefined,
      () => {
        // Fallback: make cutaway cowl visible if GLB fails to load
        leftCowlMat.opacity = 1.0;
        resolve(false);
      }
    );
  });

  return { root, leftNacelleAnchor: leftAnchor, leftCowl, leftCowlLip, leftCowlWire, glbLoaded };
}
