import * as THREE from 'three';

// Ground-plane coordinates and the ring radii are in kilometres. Major
// rings remain fixed as the camera recedes. Finer divisions dissolve once
// the gap between them would be only a few pixels.
export const RANGES_KM = [100, 500, 1000, 5000];

function dialMaterial() {
  const mat = new THREE.ShaderMaterial({
    extensions: { derivatives: true },
    uniforms: { uExtent: { value: 1 }, uGain: { value: 0 } },
    vertexShader: /* glsl */`
      #include <common>
      #include <logdepthbuf_pars_vertex>
      uniform float uExtent;
      varying vec2 vKM;
      void main() {
        vKM = position.xz * uExtent;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: /* glsl */`
      #include <common>
      #include <logdepthbuf_pars_fragment>
      uniform float uExtent, uGain;
      varying vec2 vKM;
      // Pixel distance to the nearest multiple, with no derivative
      // discontinuity at the line itself.
      float lineAt(float d, float period, float px) {
        float gap = abs(fract(d / period + 0.5) - 0.5) * period / px;
        return (1. - smoothstep(0.0, 1.05, gap)) * smoothstep(7., 27., period / px);
      }
      void main() {
        #include <logdepthbuf_fragment>
        float r = length(vKM);
        float px = max(fwidth(r), 0.0001);
        float fade = 1. - smoothstep(0.52, 0.96, r / uExtent);
        // Compute angular pixel size from the tangent, avoiding the seam
        // in atan at the negative X axis and the singularity at the pole.
        vec2 tangent = vec2(-vKM.y, vKM.x) / max(r, 0.001);
        float tp = max(abs(dot(tangent, dFdx(vKM))) + abs(dot(tangent, dFdy(vKM))), 0.001);
        float arc = r > 0.0001 ? atan(vKM.y, vKM.x) / 6.2831853 : 0.;
        float turnPx = tp / max(r * 6.2831853, 0.001);
        float dashes = smoothstep(0.16, 0.27, abs(fract(arc * 120.) - 0.5));
        float major = max(lineAt(r, 500., px) * 0.77, lineAt(r, 1000., px));
        float minor = lineAt(r, 100., px) * mix(0.28, 0.58, dashes);
        float spoke = lineAt(arc, 0.25, turnPx) * (0.25 + 0.18 * dashes);
        float tick = lineAt(arc, 1. / 36., turnPx) * lineAt(r, 500., px * 4.);
        float ink = max(max(major, minor), max(spoke, tick * 1.5));
        float weight = fade * smoothstep(3., 25., r / px) * uGain;
        gl_FragColor = vec4(vec3(.095, .46, .71) * ink * weight, 1.);
      }`,
    transparent: true, depthWrite: false, side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending
  });
  mat.forceSinglePass = true;
  return mat;
}

export class RangeGrid extends THREE.Group {
  constructor() {
    super();
    this.name = 'rangeGrid';
    this.dial = new THREE.Mesh(new THREE.PlaneGeometry(2, 2).rotateX(-Math.PI / 2), dialMaterial());
    this.add(this.dial);
    this.reference = null;
    this.point = new THREE.Vector3();
  }

  update(camera, distance, clean) {
    this.reference = null;
    this.visible = !clean && distance > 45;
    if (!this.visible) return;
    const gain = THREE.MathUtils.smoothstep(distance, 45, 280);
    const span = 2 * Math.tan(camera.fov * Math.PI / 360);
    const extent = Math.max(100, distance * span * 0.86);
    this.dial.scale.setScalar(extent);
    const u = this.dial.material.uniforms;
    u.uExtent.value = extent;
    u.uGain.value = gain * 0.16;

    // One readable range reference on the near arc. The correct world
    // radius is used even if a different ship is under the orbit pivot.
    for (const km of RANGES_KM) {
      if (km < extent * 0.15 || km > extent * 0.75) continue;
      this.point.set(0, 0, km).project(camera);
      if (this.point.z > 1 || Math.abs(this.point.x) > 0.76 || this.point.y > -0.22 || this.point.y < -0.78) continue;
      // The HUD renders type at CSS resolution even when the 3D pass is
      // downsampled or anti-aliased. Coordinates are fractions of the view.
      this.reference = { km, x: (1 + this.point.x) / 2, y: (1 - this.point.y) / 2 };
      break;
    }
  }
}
