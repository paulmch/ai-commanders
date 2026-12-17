// Rebuild assets/ships.webp in the local Vite viewer's browser console:
// (await import('/scripts/ship_portraits.mjs')).savePortraits()
// These are the viewer's own kits. One small atlas lets the draft and
// registry show them without a WebGL context or frame loop for each row.
import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { buildHull, buildShipMaterials, HULL_CLASSES, hullSize } from '../src/render/Hulls.js';
import { SceneManager } from '../src/SceneManager.js';
import { disposeTree } from '../src/render/Environment.js';

export function renderPortraits() {
  const width = 256, height = 100;
  const atlas = document.createElement('canvas');
  atlas.width = 2 * width;
  atlas.height = HULL_CLASSES.length * height;
  const ctx = atlas.getContext('2d');
  ctx.imageSmoothingQuality = 'high';
  const r = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  r.setSize(width * 3, height * 3);
  r.toneMapping = THREE.ACESFilmicToneMapping;
  r.toneMappingExposure = 1.22;
  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-width / height, width / height, 1, -1, 0.1, 100);
  camera.position.set(-12, 6, 6);
  camera.lookAt(0, 0, 0);
  camera.updateMatrixWorld();
  const studio = new RoomEnvironment(r);
  const pmrem = new THREE.PMREMGenerator(r);
  const env = pmrem.fromScene(studio);
  scene.environment = env.texture;
  const sun = new THREE.DirectionalLight(0xffefd8, 3.6);
  sun.position.set(-6, 8, 3);
  const edge = new THREE.DirectionalLight(0x9bdcff, 5);
  edge.position.set(1, 2, -3);
  scene.add(sun, edge);
  for (const [row, type] of HULL_CLASSES.entries()) {
    for (const [col, faction] of ['alpha', 'beta'].entries()) {
      const ship = new THREE.Group(), size = hullSize(type);
      const engines = SceneManager.prototype.getEngineConfig(type, size);
      buildHull(type, ship, size, buildShipMaterials(faction), engines, 1337);
      scene.add(ship);
      // Fit the visible kit in view space, including long antennae.
      ship.updateMatrixWorld();
      const bounds = new THREE.Box3();
      const p = new THREE.Vector3(), transform = new THREE.Matrix4();
      ship.traverseVisible(o => {
        if (!o.isMesh || o.isInstancedMesh) return;
        transform.multiplyMatrices(camera.matrixWorldInverse, o.matrixWorld);
        const pos = o.geometry.attributes.position;
        for (let i = 0; i < pos.count; i++) bounds.expandByPoint(p.fromBufferAttribute(pos, i).applyMatrix4(transform));
      });
      const extent = bounds.getSize(new THREE.Vector3());
      const center = bounds.getCenter(new THREE.Vector3());
      const scale = 1.91 / Math.max(extent.y, extent.x * height / width);
      ship.scale.setScalar(scale);
      ship.position.set(-center.x, -center.y, 0).applyQuaternion(camera.quaternion).multiplyScalar(scale);
      r.render(scene, camera);
      ctx.drawImage(r.domElement, col * width, row * height, width, height);
      ship.removeFromParent();
      disposeTree(ship);
    }
  }
  env.dispose();
  studio.dispose();
  pmrem.dispose();
  r.dispose();
  return atlas.toDataURL('image/webp', 0.93);
}

export function savePortraits() {
  const file = document.createElement('a');
  file.download = 'ships.webp';
  file.href = renderPortraits();
  file.click();
}
