// Key frames of the film as slide parts: art with the lettering left out, plus every string with its place, size and colour.
// node frames.cjs <video dir> <out dir>
const { chromium } = require('playwright'), fs = require('fs'), path = require('path');
const [V, OUT] = [path.resolve(process.argv[2]), path.resolve(process.argv[3])]; fs.mkdirSync(OUT, { recursive: true });
// t: a time or an expression in the page; dx, dy, s: placement of the scene; drop: lettering left out; gone: area emptied for a native chart or table
const F = [
  { id: 'title', t: '29.0', drop: '.', post: 'ctx.clearRect(0,0,1920,700)' },
  { id: 'towers', t: '8.6', full: 1 }, { id: 'street', t: '19.8', full: 1 },
  { id: 'why1', t: '39.0', dy: 84, drop: '^Transmission$' }, { id: 'why2', t: '49.9', dy: 66, drop: '^(A feeder|Three phases, each)' }, { id: 'why3', at: 63, t: '66', dy: -20, drop: '^(Unbalanced power|Every conductor)' }, { id: 'why5', t: '80.3', dy: 70 },
  { id: 'b1', t: '97.4', s: .93, dx: 7.7, dy: 54 }, { id: 'b2', t: '109.6', s: .93, dx: 7.7, dy: 54 }, { id: 'b3', at: 117, t: '125', dy: 20, drop: '^An exact solver', post: "[0,1,2,3].forEach(i=>{miniFeeder(160+i*112,452,1,C.ink);miniFeeder(160+i*112,770,1,C.bad)});arrow(590,470,738,532,C.ink,6,18);arrow(590,752,738,690,C.ink,6,18);arrow(1158,532,1306,450,C.ink,6,18);arrow(1158,690,1306,740,C.ink,6,18)" },
  { id: 'b4', t: '132.1', dy: 50 }, { id: 'b5', t: '142.2', dy: 50 },
  { id: 'b6', t: "cue('b6','learns only')+.72", dy: 60, drop: '^plus the', pre: 'const o = blocks; blocks = (t, T) => { o(t, [0, 0, 0, 0, 1e9, 1e9]); blocks = o; }' },
  { id: 'b7', t: "cue('b7','Message')-.55", dy: 60 }, { id: 'b8', t: '169.9', dy: 60 }, { id: 'b9', t: "cue('b9','it pays')+.45", dy: 60, drop: '^penalty' },
  { id: 'r2', t: '201.63', dy: 80, gone: [110, 290, 1190, 850], post: "box(110,130,1080,780,22,'#fff',phaseEdge(110,130,1190,910),3)" },
  { id: 'r3', t: '212.13', dy: -14, drop: '^Where it falls', gone: [110, 400, 1810, 800], post: "[110,980].forEach(x=>box(x,250,830,640,22,'#fff',phaseEdge(x,250,x+830,890),3))" },
  { id: 'r4', t: '221.63', dy: -14, drop: '^What you get' },
  { id: 'u1', t: '246.83', s: .955, dx: 43, dy: 96 },
  { id: 'u3', t: "cue('u4','the convergence')+.79", s: .955, dx: 43, dy: 96, drop: '×$', gone: [70, 344, 1000, 960], post: "box(70,344,930,616,22,'#fff')" },
  { id: 'u6', t: '285.53', s: .955, dx: 43, dy: 96, gone: [70, 384, 1000, 960], post: "box(70,384,930,576,22,'#fff')" },
  { id: 'u8', t: "lerp(cue('u8','Step the')-.4,E('u8')+.5,18/23.5)", s: .955, dx: 43, dy: 96, gone: [70, 312, 1000, 960], post: "box(70,312,930,648,22,'#fff')" },
  { id: 'u9', t: "E('u9')", dy: 0, drop: '^Bring your' }, { id: 'end', t: '334.64', full: 1, drop: '.' },
];
(async () => {
  const b = await chromium.launch(), p = await b.newPage({ viewport: { width: 1920, height: 1080 } }); p.on('pageerror', e => console.log('PAGE ERROR', e.message));
  // small changes to the scenes for a still slide; each must still match the film's source
  const PATCH = { 'scenes_a.js': [["S('o3') + 5.4", 'DUR'], ["'rooftop solar', 560, 640", "'rooftop solar', 1110, 640"]], 'scenes_b.js': [['const stepBar = (t, k, a) =>', 'const stepBar = (t, k, a) => window.DECK ? 0 :'], ['[280, 380]]', '[285, 335]]']] };
  for (const [f, R] of Object.entries(PATCH)) { let src = fs.readFileSync(`${V}/src/${f}`, 'utf8'); for (const [a, b] of R) { if (src.split(a).length !== 2) throw new Error(`${f}: "${a}" must occur once`); src = src.replace(a, () => b); } await p.route('**/' + f, r => r.fulfill({ contentType: 'text/javascript', body: src })); }
  await p.goto('file://' + V + '/src/index.html'); await p.evaluate(() => window.ready);
  await p.evaluate(() => { window.DECK = 1; window.REC = []; const T0 = text, W0 = wash; window.WASH0 = W0;
    text = (s, x, y, o = {}) => { const m = ctx.getTransform(), a = ctx.globalAlpha * clamp(o.a ?? 1); if (a <= .002) return 0; const { size = 32, w = 500, c = C.ink, f = SANS, al = 'left', ls = 0 } = o; if (s.length < 2 || / kV, \d+ Hz$/.test(s)) return T0(s, x, y, o);
      const wd = measure(s, size, w, f), X = m.a * x + m.c * y + m.e, Y = m.b * x + m.d * y + m.f; if (a < .55 || Math.abs(m.b) > .01) return wd; REC.push({ s, x: X / 2, y: Y / 2, z: size * m.a / 2, w, c, mono: f === MONO, al, ls, wd: wd * m.a / 2, aw: arial(s, size * m.a / 2, w), ox: x, oy: y }); return wd; };
    window.arial = (s, z, w) => { ctx.save(); ctx.font = `${w >= 600 ? 700 : 400} ${z}px "Liberation Sans"`; const v = ctx.measureText(s).width; ctx.restore(); return v; };
    codeLine = (s, x, y, z, n) => { const re = /(#.*$)|("[^"]*"?)|([A-Za-z_][\w]*)|(\d[\d.]*)|(\s+)|(.)/g, runs = []; let m; while (m = re.exec(s)) { let c = '#DCE4F5', w = 450; if (m[1]) c = '#8696BC'; else if (m[2]) c = '#7FE0C8'; else if (m[3]) { if (KW.test(m[3])) { c = '#FF9DB8'; w = 600; } else if (s[m.index + m[3].length] === '(') c = '#A9B4FF'; } else if (m[4]) c = '#FFC98F'; else if (m[6]) c = '#A4B1D0'; if (s.startsWith('$')) c = m.index ? '#DCE4F5' : '#7FE0C8'; const q = runs[runs.length - 1]; if (q && (m[5] || (q.c === c && q.w === w))) q.s += m[0]; else runs.push({ s: m[0], c, w }); }
      const T = ctx.getTransform(); if (s) REC.push({ runs, s, x: (T.a * x + T.e) / 2, y: (T.d * y + T.f) / 2, z: z * T.a / 2, mono: true, code: true, al: 'left', w: 450, wd: measure(s, z, 450, MONO) * T.a / 2 }); return measure('0', z, 450, MONO); };
    wash = () => { const f = window.CUR; ctx.translate(f.dx || 0, f.dy || 0); ctx.scale(f.s || 1, f.s || 1); }; });
  const save = (n, d) => fs.writeFileSync(`${OUT}/${n}`, Buffer.from(d.split(',')[1], 'base64')), out = {};
  for (const f of F) { const r = await p.evaluate(f => { window.CUR = f; REC.length = 0; const cv = document.createElement('canvas'); cv.width = 3840; cv.height = 2160; const x = cv.getContext('2d', { willReadFrequently: true }); const t = (0, eval)(f.t); const tt = f.at ?? t, fn = FN.find(([a, b]) => tt >= a && tt < b)[2];
      if (f.pre) (0, eval)(f.pre.replace('const o', 'var o')); ctx = x; x.save(); x.scale(2, 2); fn(t); if (f.post) (0, eval)(f.post); x.restore(); ctx = main;
      let L = REC.map(q => ({ ...q })); if (f.drop) L = L.filter(q => !new RegExp(f.drop).test(q.s)); if (f.gone) { const [a, c, d, e] = f.gone; L = L.filter(q => q.code || !(q.ox >= a && q.ox <= d && q.oy >= c && q.oy <= e)); }
      if (f.full) return { L, t, img: cv.toDataURL('image/jpeg', .93), box: [0, 0, 1920, 1080] };
      const D = x.getImageData(0, 0, 3840, 2160).data; let x0 = 3840, y0 = 2160, x1 = 0, y1 = 0; for (let j = 0; j < 2160; j += 2) for (let i = 0; i < 3840; i += 2) if (D[(j * 3840 + i) * 4 + 3] > 2) { if (i < x0) x0 = i; if (i > x1) x1 = i; if (j < y0) y0 = j; if (j > y1) y1 = j; }
      x1 = Math.min(3840, x1 + 2); y1 = Math.min(2160, y1 + 2); const o = document.createElement('canvas'); o.width = x1 - x0; o.height = y1 - y0; o.getContext('2d').drawImage(cv, -x0, -y0); return { L, t, img: o.toDataURL('image/png'), box: [x0 / 2, y0 / 2, (x1 - x0) / 2, (y1 - y0) / 2] }; }, f);
    const n = f.id + (f.full ? '.jpg' : '.png'); save(n, r.img); out[f.id] = { t: r.t, art: n, box: r.box, text: r.L }; console.log(f.id, r.t.toFixed(1), n, (fs.statSync(`${OUT}/${n}`).size / 1024 | 0) + 'KB', r.box.map(v => v | 0).join(','), r.L.length + ' strings', 'wide:', r.L.filter(q => !q.mono && q.aw / q.wd > 1.04).map(q => q.s.slice(0, 18) + ' ' + (q.aw / q.wd).toFixed(2)).slice(0, 4).join('; ')); }
  // background washes, with a grain of dither against banding
  for (const [n, t] of [['wash_title', 28], ['wash', 214]]) save(n + '.jpg', await p.evaluate(t => { const cv = document.createElement('canvas'); cv.width = 1920; cv.height = 1080; ctx = cv.getContext('2d'); WASH0(t); const I = ctx.getImageData(0, 0, 1920, 1080), R = rng(5); for (let i = 0; i < I.data.length; i += 4) { const n = (R() + R() - 1) * 3; I.data[i] += n; I.data[i + 1] += n; I.data[i + 2] += n; } ctx.putImageData(I, 0, 0); ctx = main; return cv.toDataURL('image/jpeg', .9); }, t));
  const D = await p.evaluate(() => ({ lines: DATA.timeline.lines, sweep: DATA.sweep.map(s => ({ k: s.k, p: s.p, ok: s.ok, pmin: s.pmin, xmin: s.xmin })), day: DATA.day.map(s => ({ h: s.h, load: s.load, pv: s.pv, lo: s.lo })), settled: { ...DATA.hero.settled, vmin: 0 } }));
  fs.writeFileSync(OUT + '/frames.json', JSON.stringify({ frames: out, ...D })); await b.close(); })();
