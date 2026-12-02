import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

// This sensor camera uses authoritative state. It has no game HUD, clock,
// interpolation, racing line, procedural rain, or adaptive graphics quality.
const renderer = new THREE.WebGLRenderer({ antialias: false, alpha: false, preserveDrawingBuffer: false });
renderer.setPixelRatio(1);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NoToneMapping;
document.body.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x91b9d4);
scene.add(new THREE.HemisphereLight(0xffffff, 0x73776b, 2.2));
const sun = new THREE.DirectionalLight(0xffffff, 2.0);
sun.position.set(50, 100, 30);
scene.add(sun);
const camera = new THREE.PerspectiveCamera(90, 1, 0.1, 1500);
// Original presentation geometry. It is never included in sensor observations.
const car = new THREE.Group();
const bodyMaterial = new THREE.MeshLambertMaterial({ color: 0xd83b25 });
const glassMaterial = new THREE.MeshLambertMaterial({ color: 0x1d3348 });
function carBox(size, position, material) {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(...size), material);
  mesh.position.set(...position);
  car.add(mesh);
}
carBox([1.6,0.55,3.7],[0,0,0],bodyMaterial);
carBox([1.35,0.5,1.85],[0,0.5,-0.25],glassMaterial);
carBox([1.4,0.1,1.9],[0,0.8,-0.25],bodyMaterial);
const tyreMaterial = new THREE.MeshLambertMaterial({ color: 0x17191b });
for (const side of [-1,1]) for (const axle of [-1.15,1.15]) {
  const wheel = new THREE.Mesh(new THREE.CylinderGeometry(0.32,0.32,0.24,16),tyreMaterial);
  wheel.rotation.z = Math.PI / 2;
  wheel.position.set(side*0.82,-0.12,axle);
  car.add(wheel);
}
const lampMaterial = new THREE.MeshBasicMaterial({ color: 0xffe8a6 });
for (const side of [-1,1]) carBox([0.35,0.14,0.04],[side*0.55,0.05,1.87],lampMaterial);
scene.add(car);
const ground = new THREE.Mesh(new THREE.PlaneGeometry(10000,10000), new THREE.MeshLambertMaterial({ color: 0x70965a }));
ground.rotation.x = -Math.PI / 2;
ground.position.y = -10;
scene.add(ground);
let track = null;
let target = null;
let width = 64;
let height = 64;
let pixels = null;

function disposeTree(root) {
  root.traverse((o) => {
    o.geometry?.dispose();
    for (const m of (Array.isArray(o.material) ? o.material : o.material ? [o.material] : [])) {
      for (const value of Object.values(m)) if (value?.isTexture) value.dispose();
      m.dispose();
    }
  });
}
function resize(w, h) {
  if (!Number.isInteger(w) || !Number.isInteger(h) || w < 8 || h < 8 || w > 1920 || h > 1080) throw new Error('Invalid image dimensions');
  width = w; height = h;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  target?.dispose();
  target = new THREE.WebGLRenderTarget(w, h, { depthBuffer: true, stencilBuffer: false });
  target.texture.colorSpace = THREE.SRGBColorSpace;
  pixels = new Uint8Array(w * h * 4);
}
function checkState(state) {
  if (state.position?.length !== 3 || state.quaternion?.length !== 4 || ![...state.position,...state.quaternion].every(Number.isFinite)) throw new Error('Invalid authoritative pose');
}
async function reset({ track_url, width: w = 64, height: h = 64, fov = 90 }) {
  if (track) { scene.remove(track); disposeTree(track); track = null; }
  resize(w,h);
  camera.fov = fov;
  camera.updateProjectionMatrix();
  if (track_url) {
    const gltf = await new GLTFLoader().loadAsync(track_url);
    track = gltf.scene;
    track.traverse((o) => {
      if (/^Track_(Collider|Centreline|Start|PitLane)/i.test(o.name)) o.visible = false;
    });
    scene.add(track);
    const bounds = new THREE.Box3().setFromObject(track);
    if (!bounds.isEmpty()) ground.position.y = bounds.min.y - 0.15;
  }
  renderer.compile(scene,camera);
  return { width,height,renderer: renderer.getContext().getParameter(renderer.getContext().RENDERER) };
}
function render({ state, view = 'sensor' }) {
  checkState(state);
  if (!target) resize(64,64);
  const pos = new THREE.Vector3(...state.position);
  const quat = new THREE.Quaternion(...state.quaternion).normalize();
  car.position.copy(pos).add(new THREE.Vector3(0,0.45,0));
  car.quaternion.copy(quat);
  car.visible = view === 'spectator';
  const offset = view === 'spectator' ? new THREE.Vector3(0,3.8,-9) : new THREE.Vector3(0,1.15,1.8);
  const aim = view === 'spectator' ? new THREE.Vector3(0,0.7,8) : new THREE.Vector3(0,1.05,35);
  camera.position.copy(offset.applyQuaternion(quat).add(pos));
  camera.up.copy(new THREE.Vector3(0,1,0).applyQuaternion(quat));
  camera.lookAt(aim.applyQuaternion(quat).add(pos));
  camera.updateMatrixWorld();
  renderer.setRenderTarget(target);
  renderer.render(scene,camera);
  renderer.readRenderTargetPixels(target,0,0,width,height,pixels);
  renderer.setRenderTarget(null);
  const rgb = new Uint8Array(width*height*3);
  for (let y=0;y<height;y++) for (let x=0;x<width;x++) {
    const from=((height-1-y)*width+x)*4, to=(y*width+x)*3;
    rgb[to]=pixels[from]; rgb[to+1]=pixels[from+1]; rgb[to+2]=pixels[from+2];
  }
  let binary='';
  const chunk=8192;
  for (let i=0;i<rgb.length;i+=chunk) binary+=String.fromCharCode(...rgb.subarray(i,i+chunk));
  return { width,height,channels:3,dtype:'uint8',rgb_base64:btoa(binary),tick:state.tick,step_id:state.step_id,sim_time:state.sim_time };
}
window.corsaSensor = { reset,render,dispose:()=>{track&&disposeTree(track);target?.dispose();renderer.dispose();} };
window.corsaSensorReady = true;
