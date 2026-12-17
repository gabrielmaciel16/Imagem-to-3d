import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

let renderer, scene, camera, controls, object, resizeObserver, lamps;
const view = { exposure: 1.05, angle: 0, background: '#111722', spin: false };

// Light, background and turning chosen on the page; kept even before the first model.
window.viewerSettings = (changes) => {
  Object.assign(view, changes);
  if (!renderer) return;
  renderer.toneMappingExposure = view.exposure;
  scene.background.set(view.background);
  lamps.rotation.y = THREE.MathUtils.degToRad(view.angle);
  controls.autoRotate = view.spin;
};

window.showModel = async (url) => {
  const host = document.querySelector('#viewer');
  if (!renderer) {
    scene = new THREE.Scene();
    scene.background = new THREE.Color(0x111722);
    camera = new THREE.PerspectiveCamera(45, host.clientWidth / host.clientHeight, 0.01, 100);
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    renderer.setSize(host.clientWidth, host.clientHeight);
    host.appendChild(renderer.domElement);
    controls = new OrbitControls(camera, renderer.domElement);
    // Metallic surfaces are black without something to reflect.
    scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environmentIntensity = 0.5;
    scene.add(new THREE.HemisphereLight(0xe8efff, 0x34384a, 1.0));
    lamps = new THREE.Group();
    scene.add(lamps);
    const key = new THREE.DirectionalLight(0xfff0db, 2.4); key.position.set(4, 6, 5); lamps.add(key);
    const fill = new THREE.DirectionalLight(0xb7d0ff, 1.0); fill.position.set(-5, 2, 3); lamps.add(fill);
    const rim = new THREE.DirectionalLight(0xffffff, 1.8); rim.position.set(-2, 4, -5); lamps.add(rim);
    resizeObserver = new ResizeObserver(() => { const w=host.clientWidth,h=host.clientHeight;if(!w||!h)return;camera.aspect=w/h;camera.updateProjectionMatrix();renderer.setSize(w,h) });
    resizeObserver.observe(host);
    function frame() {
      requestAnimationFrame(frame);
      controls.update();
      renderer.render(scene, camera);
    }
    frame();
    window.viewerSettings({});
  }
  if (object) {
    scene.remove(object.scene);
    object.scene.traverse(node => {
      if (!node.isMesh) return;
      node.geometry.dispose();
      for (const material of [node.material].flat()) {
        for (const value of Object.values(material)) if (value?.isTexture) value.dispose();
        material.dispose();
      }
    });
  }
  object = await new GLTFLoader().loadAsync(url);
  scene.add(object.scene);
  const box = new THREE.Box3().setFromObject(object.scene);
  const center = box.getCenter(new THREE.Vector3());
  const size = Math.max(...box.getSize(new THREE.Vector3()).toArray());
  controls.target.copy(center);
  camera.position.copy(center).add(new THREE.Vector3(size * 0.7, size * 0.35, size * 1.4));
  camera.near = Math.max(0.001, size / 1000);
  camera.far = Math.max(10, size * 20);
  camera.updateProjectionMatrix();
  controls.update();
};
