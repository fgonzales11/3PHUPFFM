// Drawing helpers. Every frame is a pure function of time, so renders are repeatable.
const W = 1920, H = 1080, TAU = Math.PI * 2;
const C = { ink: '#16203A', soft: '#56617B', faint: '#9AA4B8', line: '#D3DAE6', paper: '#FFFFFF', night: '#111B33', night2: '#1B2848',
  A: '#C2255C', B: '#12A594', C: '#4F46C8', N: '#7C879E', low: '#F5923B', mid: '#93A0B8', high: '#4FB2F0', ok: '#12A594', bad: '#E5484D' };
const PH = [C.A, C.B, C.C];
let ctx;
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x)), lerp = (a, b, u) => a + (b - a) * u;
const out3 = u => 1 - (1 - u) ** 3, io = u => u < .5 ? 4 * u ** 3 : 1 - (-2 * u + 2) ** 3 / 2, lin = u => u;
const back = u => { const c = 1.4; return 1 + (c + 1) * (u - 1) ** 3 + c * (u - 1) ** 2; };
const P = (t, a, d = .7, e = out3) => e(clamp((t - a) / d));           // progress of a move that starts at a
const win = (t, a, b, f = .5) => P(t, a, f, io) * (1 - P(t, b - f, f, io)); // visible between a and b
const TL = DATA.timeline.lines, DUR = DATA.timeline.dur;
const S = id => TL[id].s, E = id => TL[id].e;
// time at which a phrase is spoken, estimated from its position in the line
const cue = (id, phrase, off = 0) => { const l = TL[id], i = phrase ? (phrase[0] === '<' ? l.say.toLowerCase().lastIndexOf(phrase.slice(1).toLowerCase()) : l.say.toLowerCase().indexOf(phrase.toLowerCase())) : 0;
  if (i < 0) throw new Error(`cue not found: ${id} "${phrase}"`); return l.s + (l.e - l.s) * i / l.say.length + off; };
const rng = s => () => { s |= 0; s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
const mix = (a, b, u) => { const x = hex(a), y = hex(b); return '#' + x.map((v, i) => Math.round(lerp(v, y[i], clamp(u))).toString(16).padStart(2, '0')).join(''); };
const rgba = (h, a) => { const c = hex(h); return `rgba(${c[0]},${c[1]},${c[2]},${a})`; };
const withA = (a, fn) => { if (a <= .002) return; ctx.save(); ctx.globalAlpha *= clamp(a); fn(); ctx.restore(); };
const at = (x, y, s, fn, r = 0) => { ctx.save(); ctx.translate(x, y); if (r) ctx.rotate(r); if (s !== 1) ctx.scale(s, s); fn(); ctx.restore(); };
const SANS = '"Schibsted Grotesk Variable"', MONO = '"Spline Sans Mono Variable"';
function text(s, x, y, o = {}) { const { size = 32, w = 500, c = C.ink, f = SANS, al = 'left', a = 1, ls = 0, bl = 'alphabetic' } = o; if (a <= .002) return 0;
  ctx.save(); ctx.globalAlpha *= clamp(a); ctx.font = `${w} ${size}px ${f}`; ctx.fillStyle = c; ctx.textAlign = al; ctx.textBaseline = bl; ctx.letterSpacing = ls + 'px'; ctx.fillText(s, x, y); const m = ctx.measureText(s).width; ctx.restore(); return m; }
const measure = (s, size, w = 500, f = SANS) => { ctx.save(); ctx.font = `${w} ${size}px ${f}`; const m = ctx.measureText(s).width; ctx.restore(); return m; };
const rise = (s, x, y, t, a, o = {}) => { const u = P(t, a, .8); text(s, x, y + (1 - u) * 26, { ...o, a: u * (o.a ?? 1) }); };
const line = (x1, y1, x2, y2, c = C.ink, w = 3, dash) => { ctx.strokeStyle = c; ctx.lineWidth = w; ctx.lineCap = 'round'; if (dash) ctx.setLineDash(dash); ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke(); if (dash) ctx.setLineDash([]); };
const grow = (x1, y1, x2, y2, u, c, w, dash) => u > 0 && line(x1, y1, lerp(x1, x2, u), lerp(y1, y2, u), c, w, dash);
const dot = (x, y, r, c, stroke, sw = 3) => { if (r <= 0) return; ctx.beginPath(); ctx.arc(x, y, r, 0, TAU); if (c) { ctx.fillStyle = c; ctx.fill(); } if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = sw; ctx.stroke(); } };
const rr = (x, y, w, h, r) => { ctx.beginPath(); ctx.roundRect(x, y, w, h, r); };
const box = (x, y, w, h, r, fill, stroke, sw = 2) => { rr(x, y, w, h, r); if (fill) { ctx.fillStyle = fill; ctx.fill(); } if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = sw; ctx.stroke(); } };
const arrow = (x1, y1, x2, y2, c = C.ink, w = 4, hd = 13) => { const a = Math.atan2(y2 - y1, x2 - x1); line(x1, y1, x2 - Math.cos(a) * hd * .8, y2 - Math.sin(a) * hd * .8, c, w); ctx.fillStyle = c; ctx.beginPath(); ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - hd * Math.cos(a - .5), y2 - hd * Math.sin(a - .5)); ctx.lineTo(x2 - hd * Math.cos(a + .5), y2 - hd * Math.sin(a + .5)); ctx.fill(); };
const phaseEdge = (x, y, x2, y2) => { const g = ctx.createLinearGradient(x, y, x2, y2); g.addColorStop(0, C.A); g.addColorStop(.5, C.B); g.addColorStop(1, C.C); return g; };
// Light wash: three tints, 120 degrees apart, turning slowly. The three phases, as weather.
function wash(t) { ctx.fillStyle = '#F6F8FC'; ctx.fillRect(0, 0, W, H);
  ['#F9C9D9', '#B9EBDF', '#CBCBF8'].forEach((c, k) => { const a = t * .055 + k * TAU / 3 + .6, x = W / 2 + Math.cos(a) * W * .52, y = H / 2 + Math.sin(a) * H * .62, r = 900 + 70 * Math.sin(t * .2 + k * 2), g = ctx.createRadialGradient(x, y, 0, x, y, r);
    g.addColorStop(0, rgba(c, .95)); g.addColorStop(.45, rgba(c, .5)); g.addColorStop(1, rgba(c, 0)); ctx.fillStyle = g; ctx.fillRect(0, 0, W, H); }); }
function card(x, y, w, h, o = {}) { const { r = 22, fill = 'rgba(255,255,255,.92)', edge = 0, sh = .10 } = o; ctx.save(); ctx.shadowColor = `rgba(22,32,58,${sh})`; ctx.shadowBlur = 44; ctx.shadowOffsetY = 14; box(x, y, w, h, r, fill); ctx.restore(); if (edge) box(x, y, w, h, r, null, phaseEdge(x, y, x + w, y + h), edge); }
// Chapter tag, lower left: a black slate with a three-phase edge
function tag(label, t, a, b) { const u = P(t, a, .6, io), v = P(t, b - .5, .5, io); if (u <= 0 || v >= 1) return; const w = measure(label, 38, 650) + 74, x = 96, y = 906, h = 84;
  ctx.save(); ctx.beginPath(); ctx.rect(x + (w + 10) * v, y - 4, (w + 10) * u, h + 8); ctx.clip(); ctx.fillStyle = '#0B1020'; ctx.fillRect(x, y, w, h); PH.forEach((c, k) => { ctx.fillStyle = c; ctx.fillRect(x, y + k * h / 3, 9, h / 3); });
  text(label, x + 38, y + 55, { size: 38, w: 650, c: '#fff', a: P(t, a + .3, .5) }); ctx.restore(); }
// voltage colour: below nominal warm, above nominal cool, neutral at 1.0 pu
const vcol = v => v == null ? '#3A4666' : v < .94 ? mix(C.low, '#F0442E', (.94 - v) / .16) : v < 1 ? mix(C.mid, C.low, (1 - v) / .055) : mix(C.mid, C.high, (v - 1) / .035);
const VB = 70, vbin = v => v == null ? -1 : Math.round(clamp((v - .70) / .35) * VB), vbc = Array.from({ length: VB + 1 }, (_, i) => vcol(.70 + .35 * i / VB));
