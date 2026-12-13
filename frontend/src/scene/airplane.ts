import * as THREE from "three";

export interface AirplaneRig {
  root: THREE.Group;
  leftNacelleAnchor: THREE.Vector3;
  leftCowl: THREE.Mesh;
  leftCowlWire: THREE.LineSegments;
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

export function buildAirplane(clipPlane: THREE.Plane): AirplaneRig {
  const root = new THREE.Group();

  const bodyMat = new THREE.MeshStandardMaterial({
    color: 0xcbd5e1,
    metalness: 0.35,
    roughness: 0.38,
  });
  const accentMat = new THREE.MeshStandardMaterial({
    color: 0x334155,
    metalness: 0.5,
    roughness: 0.45,
  });

  // Fuselage from LatheGeometry rotated along X axis (nose at -X, tail at +X)
  const profile: THREE.Vector2[] = [
    new THREE.Vector2(0.0, -7.2),
    new THREE.Vector2(0.32, -6.7),
    new THREE.Vector2(0.68, -5.6),
    new THREE.Vector2(0.86, -4.0),
    new THREE.Vector2(0.88, 3.2),
    new THREE.Vector2(0.62, 5.4),
    new THREE.Vector2(0.24, 6.9),
    new THREE.Vector2(0.0, 7.3),
  ];
  const fuselageGeo = new THREE.LatheGeometry(profile, 28);
  fuselageGeo.rotateZ(-Math.PI / 2);
  const fuselage = new THREE.Mesh(fuselageGeo, bodyMat);
  root.add(fuselage);

  // Swept wings (left +Z, right -Z) with slight dihedral
  const wingGeo = new THREE.ExtrudeGeometry(makeWingShape(6.8, 2.3, 0.72, 2.4), {
    depth: 0.14,
    bevelEnabled: true,
    bevelThickness: 0.03,
    bevelSize: 0.03,
    bevelSegments: 2,
  });
  wingGeo.rotateX(Math.PI / 2);

  const leftWing = new THREE.Mesh(wingGeo, bodyMat);
  leftWing.position.set(-1.1, -0.25, 0.55);
  leftWing.rotation.x = -0.07;
  root.add(leftWing);

  const rightWing = new THREE.Mesh(wingGeo, bodyMat);
  rightWing.scale.z = -1;
  rightWing.position.set(-1.1, -0.25, -0.55);
  rightWing.rotation.x = 0.07;
  root.add(rightWing);

  // Tailplane
  const tailGeo = new THREE.ExtrudeGeometry(makeWingShape(2.4, 1.15, 0.42, 0.85), {
    depth: 0.09,
    bevelEnabled: false,
  });
  tailGeo.rotateX(Math.PI / 2);

  const leftTail = new THREE.Mesh(tailGeo, bodyMat);
  leftTail.position.set(5.2, 0.2, 0.25);
  leftTail.rotation.x = -0.06;
  root.add(leftTail);

  const rightTail = new THREE.Mesh(tailGeo, bodyMat);
  rightTail.scale.z = -1;
  rightTail.position.set(5.2, 0.2, -0.25);
  rightTail.rotation.x = 0.06;
  root.add(rightTail);

  // Vertical fin
  const finShape = new THREE.Shape();
  finShape.moveTo(0, 0);
  finShape.lineTo(1.9, 0);
  finShape.lineTo(2.4, 2.3);
  finShape.lineTo(1.4, 2.3);
  finShape.closePath();
  const finGeo = new THREE.ExtrudeGeometry(finShape, { depth: 0.1, bevelEnabled: false });
  finGeo.translate(0, 0, -0.05);
  const fin = new THREE.Mesh(finGeo, accentMat);
  fin.position.set(4.5, 0.35, 0);
  root.add(fin);

  // Left nacelle (zoom target, cutaway-enabled) and right nacelle
  const leftAnchor = new THREE.Vector3(-0.35, -0.78, 2.55);
  const cowlGeo = new THREE.CylinderGeometry(0.56, 0.48, 2.35, 28, 1, true);
  cowlGeo.rotateZ(Math.PI / 2);

  const leftCowlMat = new THREE.MeshStandardMaterial({
    color: 0xdbe3ee,
    metalness: 0.45,
    roughness: 0.3,
    side: THREE.DoubleSide,
    clippingPlanes: [clipPlane],
    transparent: true,
    opacity: 1.0,
  });
  const leftCowl = new THREE.Mesh(cowlGeo, leftCowlMat);
  leftCowl.position.copy(leftAnchor);
  root.add(leftCowl);

  const leftCowlWire = new THREE.LineSegments(
    new THREE.EdgesGeometry(cowlGeo, 18),
    new THREE.LineBasicMaterial({ color: 0x38b2ac, transparent: true, opacity: 0.0 })
  );
  leftCowlWire.position.copy(leftAnchor);
  root.add(leftCowlWire);

  // Right nacelle (solid)
  const rightCowl = new THREE.Mesh(cowlGeo, bodyMat);
  rightCowl.position.set(leftAnchor.x, leftAnchor.y, -leftAnchor.z);
  root.add(rightCowl);

  return { root, leftNacelleAnchor: leftAnchor, leftCowl, leftCowlWire };
}
