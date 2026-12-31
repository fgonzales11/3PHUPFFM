const main = document.getElementById('c').getContext('2d'), lay = new OffscreenCanvas(W, H).getContext('2d'); ctx = main;
const FN = typeof SCENES === 'undefined' ? [[0, DUR, sOpen]] : SCENES();
const XF = .7;
window.ready = Promise.all(['400 20px ' + SANS, '700 20px ' + SANS, '400 20px ' + MONO].map(f => document.fonts.load(f))).then(() => true);
window.frame = t => { ctx = main; ctx.globalAlpha = 1; let first = true; for (const [a, b, fn] of FN) { if (t < a - XF / 2 || t >= b + XF / 2) continue; const u = first ? 1 : clamp((t - (a - XF / 2)) / XF); if (first) { fn(t); first = false; } else { lay.save(); lay.clearRect(0, 0, W, H); ctx = lay; fn(t); lay.restore(); ctx = main; main.save(); main.globalAlpha = io(u); main.drawImage(lay.canvas, 0, 0); main.restore(); } }
  const f = Math.max(1 - P(t, 0, .9, io), P(t, DUR - 1.1, 1, io)); if (f > 0) { main.fillStyle = `rgba(8,12,26,${f})`; main.fillRect(0, 0, W, H); } };
