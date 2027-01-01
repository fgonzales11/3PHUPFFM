/** The parts of the 3D basemap's page that the viewer uses. The page ("Living Places", from the living-world
 * repository) keeps them in `window.lb`; it has its own copy of three.js, whose classes only work with each other. */

export interface Uniform { value: unknown }
export interface Attribute { array: ArrayLike<number>; needsUpdate: boolean; isBufferAttribute?: boolean; isInterleavedBufferAttribute?: boolean }
export interface Geometry {
  type: string;
  attributes: Record<string, Attribute>;
  setAttribute(name: string, attribute: Attribute): void;
  setIndex(attribute: Attribute): void;
  dispose(): void;
}
export interface Material { type: string; visible: boolean; uniforms: Record<string, Uniform>; alphaToCoverage: boolean; dispose(): void }
export interface Mesh {
  isMesh?: boolean;
  type: string;
  name: string;
  visible: boolean;
  renderOrder: number;
  frustumCulled: boolean;
  matrixAutoUpdate: boolean;
  userData: Record<string, unknown>;
  geometry: Geometry;
  material: Material;
}
export interface Pose { x: number; z: number; dist: number; az: number; tilt: number }
interface Matrix { elements: number[] }

export interface Engine {
  canvas: HTMLCanvasElement;
  /** True stops the drawing. */
  manual: boolean;
  onFrame: ((seconds: number, now: number) => void)[];
  /** What throws shadows by day. */
  casters: unknown[];
  scene: { add(mesh: Mesh): void; remove(mesh: Mesh): void; traverse(visit: (object: Mesh) => void): void };
  rig: {
    readonly wasDrag: boolean;
    pose: Pose;
    cam: { projectionMatrix: Matrix; matrixWorldInverse: Matrix };
    snap(pose: Partial<Pose>): void;
    flyTo(pose: Partial<Pose>, seconds?: number): void;
  };
  city: {
    version: string;
    have: { g?: Set<string>; b?: Set<string> };
    height(x: number, z: number): number;
    decode(name: string): Promise<{ s: Record<string, never> } | null>;
  };
  resize(): void;
}
export interface LivingWindow extends Window {
  lb?: {
    e?: Engine;
    U?: Record<string, Uniform>;
    weather?: { cloudsOn: boolean };
    /** Why the page cannot run in this browser. */
    fallback?: string;
  };
  Float32Array: Float32ArrayConstructor;
  Uint8Array: Uint8ArrayConstructor;
  Uint32Array: Uint32ArrayConstructor;
}

export interface Classes {
  Mesh: new (geometry: Geometry, material: Material) => Mesh;
  Geometry: new () => Geometry;
  Attribute: new (array: ArrayLike<number>, size: number, normalized?: boolean) => Attribute;
  Material: new (options: Record<string, unknown>) => Material;
}

/** The page's own three.js classes, found on the objects of its scene. Null while it has not drawn enough yet. */
export function findClasses(window: LivingWindow, engine: Engine): Classes | null {
  const found: Partial<Record<keyof Classes, unknown>> = {};
  engine.scene.traverse((object) => {
    if (!object.isMesh || object.type !== "Mesh" || !object.geometry || !object.material) return;
    found.Mesh ??= object.constructor;
    if (object.material.type === "ShaderMaterial") found.Material ??= object.material.constructor;
    if (object.geometry.type === "BufferGeometry") found.Geometry ??= object.geometry.constructor;
    const { position } = object.geometry.attributes;
    if (position?.isBufferAttribute && !position.isInterleavedBufferAttribute) found.Attribute ??= position.constructor;
  });
  if (!found.Mesh || !found.Material || !found.Geometry || !found.Attribute) return null;
  // The plain class: one for floats alone would turn bytes into floats.
  for (;;) {
    const parent = Object.getPrototypeOf(found.Attribute) as Classes["Attribute"];
    if (typeof parent !== "function" || !parent.prototype) break;
    try {
      if (!new parent(new window.Float32Array(3), 3).isBufferAttribute) break;
    } catch {
      break;
    }
    found.Attribute = parent;
  }
  return found as unknown as Classes;
}
