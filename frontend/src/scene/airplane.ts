import * as THREE from "three";

export interface AirplaneRig {
  root: THREE.Group;
  leftNacelleAnchor: THREE.Vector3;
  leftCowl: THREE.Mesh;
  leftCowlLip: THREE.Mesh;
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
    color: 0x9aa4b2,
    metalness: 0.52,
    roughness: 0.34,
  });
  const darkMetalMat = new THREE.MeshStandardMaterial({
    color: 0x2b3340,
    metalness: 0.72,
    roughness: 0.32,
  });
  const lipMat = new THREE.MeshStandardMaterial({
    color: 0xc8d1dc,
    metalness: 0.88,
    roughness: 0.18,
    clippingPlanes: [clipPlane],
  });

  // Fuselage from LatheGeometry along X axis (nose -X, tail +X)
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
  const fuselageGeo = new THREE.LatheGeometry(profile, 36);
  fuselageGeo.rotateZ(-Math.PI / 2);
  root.add(new THREE.Mesh(fuselageGeo, bodyMat));

  // Swept wings (zero-bevel caps per r175 ExtrudeGeometry rule)
  const wingGeo = new THREE.ExtrudeGeometry(makeWingShape(6.8, 2.3, 0.72, 2.4), {
    depth: 0.14,
    bevelEnabled: true,
    bevelThickness: 0.02,
    bevelSize: 0.02,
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
    bevelEnabled: true,
    bevelThickness: 0,
    bevelSize: 0,
    bevelOffset: 0,
    bevelSegments: 1,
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
  const finGeo = new THREE.ExtrudeGeometry(finShape, {
    depth: 0.1,
    bevelEnabled: true,
    bevelThickness: 0,
    bevelSize: 0,
    bevelOffset: 0,
    bevelSegments: 1,
  });
  finGeo.translate(0, 0, -0.05);
  const fin = new THREE.Mesh(finGeo, darkMetalMat);
  fin.position.set(4.5, 0.35, 0);
  root.add(fin);

  // Left nacelle (zoom target, cutaway-enabled) and right nacelle
  const leftAnchor = new THREE.Vector3(-0.35, -0.78, 2.55);
  const cowlProfile: THREE.Vector2[] = [
    new THREE.Vector2(0.55, -1.16),
    new THREE.Vector2(0.59, -0.75),
    new THREE.Vector2(0.57, 0.35),
    new THREE.Vector2(0.49, 1.05),
    new THREE.Vector2(0.45, 1.18),
  ];
  const cowlGeo = new THREE.LatheGeometry(cowlProfile, 36);
  cowlGeo.rotateZ(-Math.PI / 2);

  const leftCowlMat = new THREE.MeshStandardMaterial({
    color: 0xa4aebc,
    metalness: 0.6,
    roughness: 0.28,
    side: THREE.DoubleSide,
    clippingPlanes: [clipPlane],
  });
  const leftCowl = new THREE.Mesh(cowlGeo, leftCowlMat);
  leftCowl.position.copy(leftAnchor);
  root.add(leftCowl);

  // Polished titanium intake lip ring
  const lipGeo = new THREE.TorusGeometry(0.545, 0.032, 14, 36);
  lipGeo.rotateY(Math.PI / 2);
  const leftCowlLip = new THREE.Mesh(lipGeo, lipMat);
  leftCowlLip.position.set(leftAnchor.x - 1.16, leftAnchor.y, leftAnchor.z);
  root.add(leftCowlLip);

  // Subtle architectural outline of cutaway cowl
  const leftCowlWire = new THREE.LineSegments(
    new THREE.EdgesGeometry(cowlGeo, 24),
    new THREE.LineBasicMaterial({ color: 0x6b7788, transparent: true, opacity: 0.0 })
  );
  leftCowlWire.position.copy(leftAnchor);
  root.add(leftCowlWire);

  // Right nacelle (solid)
  const rightCowl = new THREE.Mesh(cowlGeo, bodyMat);
  rightCowl.position.set(leftAnchor.x, leftAnchor.y, -leftAnchor.z);
  root.add(rightCowl);

  // Pylons connecting wings to nacelles
  const pylonGeo = new THREE.BoxGeometry(1.5, 0.36, 0.14);
  const leftPylon = new THREE.Mesh(pylonGeo, darkMetalMat);
  leftPylon.position.set(leftAnchor.x + 0.1, leftAnchor.y + 0.45, leftAnchor.z);
  root.add(leftPylon);
  const rightPylon = new THREE.Mesh(pylonGeo, darkMetalMat);
  rightPylon.position.set(leftAnchor.x + 0.1, leftAnchor.y + 0.45, -leftAnchor.z);
  root.add(rightPylon);

  return { root, leftNacelleAnchor: leftAnchor, leftCowl, leftCowlLip, leftCowlWire };
}
