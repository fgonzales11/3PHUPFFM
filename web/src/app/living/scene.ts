import type { Attribute, Classes, Engine, Geometry, LivingWindow, Material, Mesh, Uniform } from "./frame.ts";
import type { Model, paint, Strand } from "./model.ts";

// Conductors are ribbons of their true width, and never thinner than about a pixel. The shaders follow those that
// apps/pge of spatial_intelligence draws its overhead lines with. The page works in linear light and brightens or
// dims its picture afterwards, so everything here takes the light and haze of the hour, and keeps some of its own.
const RIBBON = `attribute vec4 aOther; attribute vec4 aCol; uniform vec2 uRes; uniform float uWidth,uMinPx,uMaxPx,uPad,uSwell;
varying vec4 vC; varying vec3 vW; varying vec3 vE; varying vec3 vT;
void main(){
  vec4 w=modelMatrix*vec4(position,1.); vW=w.xyz; vC=aCol; vT=aOther.xyz-position; mat4 vp=projectionMatrix*viewMatrix;
  vec4 a=vp*w, b=vp*(modelMatrix*vec4(aOther.xyz,1.));
  vec2 d=(b.xy*a.w-a.xy*b.w)*uRes; float l=length(d); d=l>0.?d/l:vec2(1.,0.);
  float side=sign(aOther.w), turn=abs(aOther.w)>1.5?-1.:1.;
  float more=1.+uSwell*aCol.a, px=more*uWidth*projectionMatrix[1][1]*uRes.y*.5/max(a.w,1e-3), hw=clamp(px,more*uMinPx,uMaxPx)*.5;
  a.xy+=vec2(-d.y,d.x)*side*(hw+uPad)*2./uRes*a.w;
  vE=vec3(side*turn*(hw+uPad),hw,clamp(px/uMinPx,0.,1.)); gl_Position=a;
}`;
// Bare metal: a round wire shines along its length where it lies square to the way from the light to the eye. By night
// the light is that of the town, from above.
const WIRE = `uniform vec3 uSunDir,uSunCol,uSkyCol,uFogCol; uniform float uFogDen,uNight; varying vec4 vC; varying vec3 vW; varying vec3 vE; varying vec3 vT;
float shine(vec3 light,vec3 eye,vec3 along){ float s=dot(along,normalize(light+eye)); return max(0.,1.-s*s); }
void main(){
  float aa=clamp(vE.y+.5-abs(vE.x),0.,1.), near=smoothstep(.04,.4,vE.z);
  vec3 paint=pow(vC.rgb,vec3(2.2)), light=uSunCol*.3+uSkyCol*.6;
  vec3 eye=normalize(cameraPosition-vW), along=normalize(vT); float across=clamp(vE.x/max(vE.y,.5),-1.,1.);
  float sun=shine(normalize(uSunDir),eye,along), sky=shine(vec3(0.,1.,0.),eye,along), core=mix(1.,.5+.75*sqrt(1.-across*across),near);
  vec3 silver=vec3(.64,.69,.76)*(light*1.5+.05+.2*uNight)*core;
  silver+=(uSunCol*(.6*pow(sun,10.)+3.5*pow(sun,120.))+(uSkyCol+.75*uNight)*(.3*pow(sky,6.)+2.2*pow(sky,60.)))*mix(.6,1.,core*near);
  vec3 heat=pow(vC.rgb,vec3(mix(2.7,2.5,uNight)))*mix(light*1.9+.1,vec3(1.3),uNight);
  vec3 c=mix(uFogCol,mix(silver,heat,vC.a),exp(-length(vW-cameraPosition)*uFogDen));
  gl_FragColor=vec4(c,aa*mix(.85,1.,vE.z));
}`;
// A dark edge around the wires: silver on a pale roof at noon would not be seen.
const EDGE = `uniform float uFogDen,uNight; varying vec4 vC; varying vec3 vW; varying vec3 vE;
void main(){ float a=clamp(vE.y+1.6-abs(vE.x),0.,1.)*mix(.62,.3,uNight)*mix(.6,1.,vE.z)*exp(-length(vW-cameraPosition)*uFogDen); gl_FragColor=vec4(.012,.016,.02,a); }`;
// Light on top of light would vanish on a sunlit street: by day the glow covers what is behind it, by night it adds to it.
const HALO = `uniform vec3 uSunCol,uSkyCol; uniform float uFogDen,uNight,uStrength; varying vec4 vC; varying vec3 vW; varying vec3 vE;
void main(){
  float r=abs(vE.x)/vE.y; if(r>1.||vC.a<.01) discard;
  float soft=mix((exp(-r*r*3.2)-.041)*1.04,(exp(-r*r*5.)-.0067)*.55+exp(-r*r*40.)*.45,uNight), far=exp(-length(vW-cameraPosition)*uFogDen);
  float a=soft*vC.a*uStrength*far; vec3 paint=pow(vC.rgb,vec3(mix(2.8,2.7,uNight)));
  vec3 c=paint*mix((uSunCol*.3+uSkyCol*.6)*2.2+.1,vec3(.8),uNight);
  gl_FragColor=vec4(c*a,a*mix(1.,.5,uNight));
}`;
const SOLID_VERTEX = `attribute vec4 aCol; uniform vec2 uRes; varying vec3 vC; varying vec3 vW; varying float vA;
void main(){ vC=aCol.rgb; vec4 w=modelMatrix*vec4(position,1.); vW=w.xyz; gl_Position=projectionMatrix*viewMatrix*w;
  vA=smoothstep(.2,.6,aCol.a*3.98*projectionMatrix[1][1]*uRes.y*.5/max(gl_Position.w,1e-3)); }`;
const SOLID = `uniform vec3 uSunDir,uSunCol,uSkyCol,uGndCol,uFogCol; uniform float uFogDen,uLamps,uNight; varying vec3 vC; varying vec3 vW; varying float vA;
void main(){ if(vA<.03) discard; vec3 n=normalize(cross(dFdx(vW),dFdy(vW))); if(dot(n,cameraPosition-vW)<0.) n=-n; vec3 a=pow(vC,vec3(2.2));
  vec3 c=a*(uSunCol*max(dot(n,normalize(uSunDir)),0.)*.9+uSkyCol*(.55+.45*n.y)+uGndCol*.25*(.5-.5*n.y)+(uLamps*.5+uNight*.5)*vec3(.34,.29,.22)*(.7+.3*n.y));
  c=mix(uFogCol,c,exp(-length(vW-cameraPosition)*uFogDen)); gl_FragColor=vec4(c,vA); }`;
const MARK_VERTEX = `attribute vec4 aShape; attribute vec4 aFill; attribute vec4 aRing; uniform vec2 uRes; uniform float uPixel;
varying vec4 vF; varying vec4 vR; varying vec3 vP;
void main(){
  vF=aFill; vR=aRing; vec3 towards=normalize(cameraPosition-position); vec4 a=projectionMatrix*viewMatrix*vec4(position+towards*1.2,1.);
  float px=max(aShape.z*projectionMatrix[1][1]*uRes.y*.5/max(a.w,1e-3),aShape.w*uPixel);
  a.xy+=aShape.xy*(px+1.)*2./uRes*a.w; vP=vec3(aShape.xy*(px+1.),px); gl_Position=a;
  if(aFill.a+aRing.a<.01) gl_Position=vec4(2.,2.,2.,1.);
}`;
const MARK = `uniform vec3 uSunCol,uSkyCol; uniform float uNight,uFade; varying vec4 vF; varying vec4 vR; varying vec3 vP;
void main(){
  float d=length(vP.xy), w=max(1.,vP.z*.24)*(vF.a>0.?1.:1.5), disc=clamp(vP.z+.5-d,0.,1.), ring=vR.a*clamp(d-(vP.z-w)+.5,0.,1.);
  float a=disc*max(vF.a,ring); if(a<.02) discard;
  vec3 c=pow(mix(vF.rgb,vR.rgb,ring),vec3(2.2))*mix((uSunCol*.3+uSkyCol*.6)*1.4+.12,vec3(.85),uNight);
  gl_FragColor=vec4(c*a*uFade,a*uFade);
}`;
// Of a bus, in the colour of its voltage.
const GLOW_VERTEX = `attribute vec4 aShape; attribute vec4 aGlow; uniform vec2 uRes; uniform float uPixel; varying vec4 vC; varying vec3 vW; varying vec2 vP;
void main(){
  vC=aGlow; vW=position; vP=aShape.xy; vec4 a=projectionMatrix*viewMatrix*vec4(position+normalize(cameraPosition-position)*.6,1.);
  float px=max(min(aShape.z*3.2*projectionMatrix[1][1]*uRes.y*.5/max(a.w,1e-3),60.),aShape.w*uPixel*2.1);
  a.xy+=aShape.xy*px*2./uRes*a.w; gl_Position=aGlow.a<.01?vec4(2.,2.,2.,1.):a;
}`;
const GLOW = `uniform vec3 uSunCol,uSkyCol; uniform float uFogDen,uNight; varying vec4 vC; varying vec3 vW; varying vec2 vP;
void main(){
  float r=length(vP); if(r>1.) discard;
  float a=(exp(-r*r*mix(2.6,4.,uNight))-mix(.0743,.0183,uNight))*.85*exp(-length(vW-cameraPosition)*uFogDen);
  vec3 c=pow(vC.rgb,vec3(mix(2.8,2.7,uNight)))*mix((uSunCol*.3+uSkyCol*.6)*2.2+.1,vec3(.9),uNight);
  gl_FragColor=vec4(c*a,a*mix(1.,.5,uNight));
}`;
const SHADOW_VERTEX = "void main(){ gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }";

const DOUBLE_SIDE = 2, CUSTOM_BLENDING = 5, ONE = 201, ONE_MINUS_ALPHA = 205;
const PREMULTIPLIED = { transparent: true, depthWrite: false, blending: CUSTOM_BLENDING, blendSrc: ONE, blendDst: ONE_MINUS_ALPHA };
/** Pixels of a wire far away. */
const THINNEST = 1.6;
/** What of the network shows through a building in front of it. */
const THROUGH = 0.28;

export type Scene = ReturnType<typeof createScene>;

/** The network in the page's own scene, drawn by its camera. */
export function createScene(window: LivingWindow, engine: Engine, classes: Classes) {
  const shared = window.lb!.U!;
  const material = (vertexShader: string, fragmentShader: string, own: Record<string, number>, options: Record<string, unknown>) => {
    const uniforms: Record<string, Uniform> = {};
    for (const [, kind, names] of `${vertexShader}${fragmentShader}`.matchAll(/uniform (\w+) ([\w,]+);/g))
      for (const name of names!.split(",")) {
        if (!(name in own) && !shared[name]) throw new Error(`The 3D map has no ${kind} ${name}`);
        uniforms[name] = name in own ? { value: own[name] } : shared[name]!;
      }
    return new classes.Material({ uniforms, vertexShader, fragmentShader, side: DOUBLE_SIDE, ...options });
  };
  const wire = material(RIBBON, WIRE, { uWidth: 0.1, uMinPx: 1, uMaxPx: 1000, uPad: 1, uSwell: 0.5 }, { transparent: true, depthWrite: false });
  const edge = material(RIBBON, EDGE, { uWidth: 0.1, uMinPx: 1, uMaxPx: 1000, uPad: 2, uSwell: 0.5 }, { transparent: true, depthWrite: false });
  const halo = (strength: number, options: object) =>
    material(RIBBON, HALO, { uWidth: 3.2, uMinPx: 9, uMaxPx: 40, uPad: 0, uSwell: 0, uStrength: strength }, { ...PREMULTIPLIED, ...options });
  const mark = (fade: number, options: object) =>
    material(MARK_VERTEX, MARK, { uPixel: 1, uFade: fade }, { ...PREMULTIPLIED, ...options });
  const glowing = material(GLOW_VERTEX, GLOW, { uPixel: 1 }, PREMULTIPLIED);
  const solid = material(SOLID_VERTEX, SOLID, {}, {});
  solid.alphaToCoverage = true;
  const shadow = material(SHADOW_VERTEX, "void main(){}", {}, { colorWrite: false });
  const halos = [halo(0.9, {}), halo(0.9 * THROUGH, { depthTest: false })], marks = [mark(1, {}), mark(THROUGH, { depthTest: false })];

  let meshes: Mesh[] = [], colours: { wires: Attribute; halos: Attribute; fills: Attribute; rings: Attribute; glows: Attribute } | null = null;

  /** Buffers have to be arrays of the page's own kind. */
  const attribute = (Kind: { new (length: number): { set(values: ArrayLike<number>): void } & ArrayLike<number> }, values: ArrayLike<number>, size: number, normalized = false) => {
    const array = new Kind(values.length);
    array.set(values);
    return new classes.Attribute(array, size, normalized);
  };
  const floats = (values: ArrayLike<number>, size: number) => attribute(window.Float32Array, values, size);
  const bytes = (values: ArrayLike<number>) => attribute(window.Uint8Array, values, 4, true);
  const quads = (count: number) => {
    const index = new Uint32Array(count * 6);
    for (let i = 0; i < count; i++) index.set([0, 1, 2, 1, 3, 2].map((corner) => i * 4 + corner), i * 6);
    return attribute(window.Uint32Array, index, 1);
  };

  function ribbon({ from, to }: Strand): { geometry: Geometry; colour: Attribute } {
    const count = from.length / 3, position = new Float32Array(count * 12), other = new Float32Array(count * 16);
    const corners = [1, -1, -2, 2];          // the side of the line; the far end sees the line the other way round
    for (let i = 0; i < count; i++) corners.forEach((corner, v) => {
      const [here, there] = v < 2 ? [from, to] : [to, from], n = i * 4 + v;
      for (let axis = 0; axis < 3; axis++) {
        position[n * 3 + axis] = here[i * 3 + axis]!;
        other[n * 4 + axis] = there[i * 3 + axis]!;
      }
      other[n * 4 + 3] = corner;
    });
    const geometry = new classes.Geometry(), colour = bytes(new Uint8Array(count * 16));
    geometry.setAttribute("position", floats(position, 3));
    geometry.setAttribute("aOther", floats(other, 4));
    geometry.setAttribute("aCol", colour);
    geometry.setIndex(quads(count));
    return { geometry, colour };
  }

  function symbols(list: Model["marks"]) {
    const corners = [[-1, -1], [1, -1], [-1, 1], [1, 1]] as const, geometry = new classes.Geometry();
    geometry.setAttribute("position", floats(list.flatMap(({ at }) => corners.flatMap(() => at)), 3));
    geometry.setAttribute("aShape", floats(list.flatMap(({ radius, pixels }) => corners.flatMap((corner) => [...corner, radius, pixels])), 4));
    const fills = bytes(new Uint8Array(list.length * 16)), rings = bytes(new Uint8Array(list.length * 16)), glows = bytes(new Uint8Array(list.length * 16));
    geometry.setAttribute("aFill", fills);
    geometry.setAttribute("aRing", rings);
    geometry.setAttribute("aGlow", glows);
    geometry.setIndex(quads(list.length));
    return { geometry, fills, rings, glows };
  }

  function add(name: string, geometry: Geometry, surface: Material, order: number) {
    const mesh = new classes.Mesh(geometry, surface);
    Object.assign(mesh, { name: `network-${name}`, renderOrder: order, matrixAutoUpdate: false, frustumCulled: false });
    engine.scene.add(mesh);
    meshes.push(mesh);
    return mesh;
  }

  function clear() {
    for (const mesh of meshes) {
      engine.scene.remove(mesh);
      const caster = engine.casters.indexOf(mesh);
      if (caster !== -1) engine.casters.splice(caster, 1);
      mesh.geometry.dispose();
    }
    meshes = [];
    colours = null;
  }

  return {
    clear,
    show(model: Model) {
      clear();
      const solids = new classes.Geometry();
      solids.setAttribute("position", floats(model.solids.position, 3));
      solids.setAttribute("aCol", bytes(model.solids.colour));
      const poles = add("poles", solids, solid, 8);
      poles.userData.depth = shadow;
      engine.casters.push(poles);
      const wires = ribbon(model.wires), glow = ribbon(model.halos), symbol = symbols(model.marks);
      add("glow-through", glow.geometry, halos[1]!, 44);
      add("glow", glow.geometry, halos[0]!, 46);
      add("buses-glow", symbol.geometry, glowing, 46.2);
      add("edges", wires.geometry, edge, 46.5);
      add("wires", wires.geometry, wire, 47);
      add("marks-through", symbol.geometry, marks[1]!, 48);
      add("marks", symbol.geometry, marks[0]!, 49);
      colours = { wires: wires.colour, halos: glow.colour, fills: symbol.fills, rings: symbol.rings, glows: symbol.glows };
    },
    /** With the colours of `paint`. */
    colour(painted: ReturnType<typeof paint>, glows: boolean) {
      if (!colours) return;
      // A colour for each end of a piece of line is for two corners; a mark has one for all four.
      const spread = ({ array }: Attribute, values: number[], corners: number) => {
        const out = array as Uint8Array;
        for (let i = 0; i < values.length / 4; i++) for (let c = 0; c < corners; c++) for (let part = 0; part < 4; part++)
          out[(i * corners + c) * 4 + part] = values[i * 4 + part]!;
      };
      spread(colours.wires, painted.wires, 2);
      spread(colours.halos, painted.halos, 2);
      spread(colours.fills, painted.fills, 4);
      spread(colours.rings, painted.rings, 4);
      spread(colours.glows, painted.glows, 4);
      for (const changed of Object.values(colours)) changed.needsUpdate = true;
      for (const surface of [...halos, glowing]) surface.visible = glows;
    },
    /** Pixels of the picture, which is drawn smaller or larger than the page, in one of the page; and how far the
     * camera is, in metres: the smallest symbols shrink when there are many in view, as on the 2D map. */
    setView(size: number, distance: number) {
      const scale = size * Math.min(1, Math.max(0.5, 1500 / distance));
      for (const surface of [...marks, glowing]) surface.uniforms.uPixel!.value = scale;
      for (const { uniforms } of [wire, edge]) uniforms.uMinPx!.value = THINNEST * size;
      for (const { uniforms } of halos) [uniforms.uMinPx!.value, uniforms.uMaxPx!.value] = [9 * scale, 40 * size];
    },
  };
}
