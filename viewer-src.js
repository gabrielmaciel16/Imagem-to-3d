import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

let renderer, scene, camera, controls, object;

window.showModel = async (url) => {
  const host = document.querySelector('#viewer');
  if (!renderer) {
    scene = new THREE.Scene();
    scene.background = new THREE.Color(0x111722);
    camera = new THREE.PerspectiveCamera(45, host.clientWidth / host.clientHeight, 0.01, 100);
    renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(host.clientWidth, host.clientHeight);
    host.appendChild(renderer.domElement);
    controls = new OrbitControls(camera, renderer.domElement);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x667799, 2));
    const light = new THREE.DirectionalLight(0xffffff, 2);
    light.position.set(3, 5, 4);
    scene.add(light);
    function frame() {
      requestAnimationFrame(frame);
      controls.update();
      renderer.render(scene, camera);
    }
    frame();
  }
  if (object) scene.remove(object.scene);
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
