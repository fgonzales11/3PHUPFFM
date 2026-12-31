// node render.cjs k n fps out_dir  -> renders slice k of n to out_dir/seg_k.mp4 (video only)
const { chromium } = require('playwright'), { spawn } = require('child_process'), { once } = require('events');
(async () => { const [k, n, fps, dir] = [+process.argv[2], +process.argv[3], +process.argv[4], process.argv[5]];
  const b = await chromium.launch(), p = await b.newPage({ viewport: { width: 1920, height: 1080 } }); let bad = 0; p.on('pageerror', e => { bad++; console.log('PAGE ERROR', e.message); });
  await p.goto('file://' + __dirname + '/src/index.html'); await p.evaluate(() => window.ready);
  const N = Math.round(await p.evaluate(() => DUR) * fps), a = Math.round(N * k / n), z = Math.round(N * (k + 1) / n), B = 10;
  const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-c:v', 'mjpeg', '-framerate', '' + fps, '-i', '-', '-vf', 'scale=in_range=pc:out_range=tv:in_color_matrix=bt601:out_color_matrix=bt709,format=yuv420p,gradfun=2.5:24',
    '-c:v', 'libx264', '-threads', '1', '-preset', 'medium', '-crf', '20', '-aq-mode', '3', '-g', '' + fps * 2, '-bf', '2', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv', `${dir}/seg_${k}.mp4`], { stdio: ['pipe', 'inherit', 'inherit'] });
  const done = once(ff, 'close'), t0 = Date.now();
  for (let i = a; i < z; i += B) { const imgs = await p.evaluate(async ([i, m, fps]) => { const c = document.getElementById('c'), o = []; for (let j = i; j < m; j++) { frame(j / fps); o.push(c.toDataURL('image/jpeg', .96).slice(23)); } return o; }, [i, Math.min(z, i + B), fps]);
    for (const s of imgs) if (!ff.stdin.write(Buffer.from(s, 'base64'))) await once(ff.stdin, 'drain'); if ((i - a) % 300 === 0) console.log(k, i - a, '/', z - a, ((Date.now() - t0) / 1000).toFixed(0) + 's'); }
  ff.stdin.end(); const [code] = await done; console.log('done', k, z - a, 'frames', 'ffmpeg', code, 'errors', bad, ((Date.now() - t0) / 1000).toFixed(0) + 's'); await b.close(); process.exit(code || bad ? 1 : 0); })();
