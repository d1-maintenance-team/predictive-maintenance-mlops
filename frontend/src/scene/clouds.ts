import * as THREE from "three";

/**
 * Live dusk backdrop: the team's reference sky (aircraft removed, public/sky/dusk_plate.jpg)
 * drawn as a full-screen pass behind the 3D aircraft and animated in the shader:
 *  - the cloud deck streams past (flow-map advection, faster near the bottom = closer),
 *  - cloud tops billow slowly (low-frequency domain warp),
 *  - high wisps drift, the low sun breathes,
 *  - the whole plate pushes in with the scroll dolly.
 * The canvas is mirrored with CSS (aircraft flies to the right), so u is pre-flipped here.
 */
export interface CloudSky {
  render: (renderer: THREE.WebGLRenderer, t: number, zoom: number, night: number) => void;
  resize: (w: number, h: number) => void;
}

const HZ = "0.355"; // plate v (bottom-up) of the cloud-deck horizon

const FRAG = /* glsl */ `
precision highp float;
uniform sampler2D tPlate;
uniform float uTime;
uniform float uZoom;
uniform float uViewAspect;
uniform float uPlateAspect;
uniform float uNight;
uniform vec2 uRes;
varying vec2 vUv;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y);
}
vec3 plate(vec2 uv) { return texture2D(tPlate, clamp(uv, vec2(0.001), vec2(0.999))).rgb; }

void main() {
  // cover-fit, mirror u to cancel the CSS mirror, push in around the horizon
  vec2 uv = vec2(1.0 - vUv.x, vUv.y);
  vec2 scale = uViewAspect > uPlateAspect ? vec2(1.0, uPlateAspect / uViewAspect) : vec2(uViewAspect / uPlateAspect, 1.0);
  uv = (uv - 0.5) * scale + 0.5;
  vec2 focus = vec2(0.62, ${HZ} + 0.08);
  uv = focus + (uv - focus) / uZoom;

  float below = smoothstep(${HZ} + 0.015, ${HZ} - 0.04, uv.y);
  float depth = clamp((${HZ} - uv.y) / ${HZ}, 0.0, 1.0); // 0 at the horizon, 1 at the bottom

  // the deck slides toward plate-left and spreads away from the horizon, faster when closer
  vec2 flow = vec2(0.9, -0.55 * depth) * (0.15 + 1.6 * depth * depth);
  flow += 0.25 * vec2(noise(uv * 6.0 + uTime * 0.05) - 0.5, noise(uv * 6.0 + 17.0 - uTime * 0.05) - 0.5);
  float ph0 = fract(uTime / 9.0);
  float ph1 = fract(uTime / 9.0 + 0.5);
  float L = 0.035;
  vec2 warp = 0.004 * vec2(noise(uv * 9.0 + uTime * 0.12), noise(uv * 9.0 - uTime * 0.1)) - 0.002;
  vec3 c0 = plate(uv + warp + flow * L * (ph0 - 0.5));
  vec3 c1 = plate(uv + warp + flow * L * (ph1 - 0.5));
  vec3 deck = mix(c0, c1, abs(1.0 - 2.0 * ph0));

  // sky: wisps drift and shear slowly
  vec2 skyUv = uv + vec2(0.004 * sin(uTime * 0.05) + 0.003 * sin(uTime * 0.03) * (uv.y - ${HZ}), 0.0);
  vec3 col = mix(plate(skyUv), deck, below);

  // the low sun breathes a little
  float d = length((uv - vec2(0.02, 0.47)) * vec2(uPlateAspect, 1.0));
  col += vec3(1.0, 0.62, 0.32) * exp(-d * 5.0) * (0.05 + 0.04 * (0.5 + 0.5 * sin(uTime * 0.6)));

  // dusk -> midnight: the same sky, re-lit as a night flight seen from a control room
  if (uNight > 0.001) {
    float lum = dot(col, vec3(0.299, 0.587, 0.114));
    vec3 night = vec3(0.016, 0.035, 0.075) + lum * vec3(0.11, 0.19, 0.33);
    // stars above the cloud deck
    vec2 sp = floor(vUv * uRes / 2.0);
    float st = step(0.9965, hash(sp)) * smoothstep(${HZ}, 1.0, uv.y) * (0.6 + 0.4 * sin(uTime * 1.3 + hash(sp + 3.1) * 40.0));
    night += vec3(0.75, 0.85, 1.0) * st * 0.7;
    // fine instrument grid, strongest near the horizon
    vec2 g = abs(fract(vUv * uRes / 64.0) - 0.5);
    float grid = (1.0 - smoothstep(0.0, 0.02, min(g.x, g.y))) * 0.05 * (0.4 + 0.6 * exp(-abs(uv.y - ${HZ}) * 6.0));
    night += vec3(0.35, 0.75, 0.9) * grid;
    // cool vignette
    float vig = smoothstep(1.25, 0.35, length(vUv - 0.5) * 1.6);
    night *= mix(0.55, 1.0, vig);
    col = mix(col, night, uNight);
  }
  gl_FragColor = vec4(col, 1.0);
}
`;

export function buildCloudSky(manager?: THREE.LoadingManager): CloudSky {
  const tex = new THREE.TextureLoader(manager).load("/sky/dusk_plate.jpg");
  tex.colorSpace = THREE.NoColorSpace; // display-encoded pixels, passed straight through
  tex.minFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;

  const uniforms = {
    tPlate: { value: tex },
    uTime: { value: 0 },
    uZoom: { value: 1 },
    uViewAspect: { value: 16 / 10 },
    uPlateAspect: { value: 2400 / 1443 },
    uNight: { value: 0 },
    uRes: { value: new THREE.Vector2(1440, 900) },
  };
  const quad = new THREE.Mesh(
    new THREE.PlaneGeometry(2, 2),
    new THREE.ShaderMaterial({
      uniforms,
      vertexShader: "varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }",
      fragmentShader: FRAG,
      depthTest: false,
      depthWrite: false,
      toneMapped: false,
    })
  );
  quad.frustumCulled = false;
  const scene = new THREE.Scene();
  scene.add(quad);
  const ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

  return {
    resize(w: number, h: number) {
      uniforms.uViewAspect.value = w / Math.max(1, h);
      uniforms.uRes.value.set(w, h);
    },
    render(renderer, t, zoom, night) {
      uniforms.uTime.value = t;
      uniforms.uNight.value = night;
      uniforms.uZoom.value = zoom;
      const prevCs = renderer.outputColorSpace;
      renderer.outputColorSpace = THREE.LinearSRGBColorSpace; // no re-encoding of the plate
      renderer.render(scene, ortho);
      renderer.outputColorSpace = prevCs;
    },
  };
}
