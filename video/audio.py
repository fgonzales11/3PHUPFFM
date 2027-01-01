"""Lay the narration on a timeline, write captions, synthesize a quiet pad, and mix."""
import json, re, sys, numpy as np, soundfile as sf
from scipy.signal import resample_poly, butter, sosfilt, sosfiltfilt
from script import LINES
SR = 48000; LEAD = 3.2
t = LEAD; tl = {}; voice = []
for id, v, cap, say, gap in LINES:
    a, sr = sf.read(f'wav/{id}.wav'); a = resample_poly(a, 2, 1)
    tl[id] = dict(s=round(t, 3), e=round(t+len(a)/SR, 3), cap=cap, say=say or cap); voice.append((t, a)); t += len(a)/SR+gap
DUR = round(t+.5, 2); N = int(DUR*SR)
json.dump(dict(dur=DUR, lines=tl), open('data/timeline.json', 'w'), indent=1)

# captions: sentences packed into at most two short lines, timed by length
def ts(x): h, r = divmod(x, 3600); m, s = divmod(r, 60); return f'{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s%1)*1000))%1000:03d}'
# one line each: a second line would hide the demo's address while the player shows its controls
SINGLE = {'c2': ['Try the demo in your browser,', 'or open the getting-started notebook', 'and build a feeder from scratch.']}
srt = []
for id, l in tl.items():
    words = l['cap'].split(); chunks = [[]]
    for w in words:
        cur = ' '.join(chunks[-1])
        if len(cur)+len(w) > 78 or (len(cur) > 42 and re.search(r'[.?:]$', cur)): chunks.append([])
        chunks[-1].append(w)
    if len(chunks) > 1 and len(' '.join(chunks[-1])) < 14: last = chunks.pop(); chunks[-1] += last
    if id in SINGLE: chunks = [c.split() for c in SINGLE[id]]; assert sum(chunks, []) == words
    tot = sum(len(' '.join(c)) for c in chunks); s = l['s']
    for c in chunks:
        c = ' '.join(c); e = s+(l['e']-l['s'])*len(c)/tot
        if len(c) > 42: k = min((i for i, ch in enumerate(c) if ch == ' '), key=lambda i: abs(i-len(c)/2)); c = c[:k]+'\n'+c[k+1:]
        srt.append((s, e, c)); s = e
open('captions.srt', 'w').write('\n'.join(f'{i+1}\n{ts(a)} --> {ts(b)}\n{c}\n' for i, (a, b, c) in enumerate(srt)))

vo = np.zeros(N)
for s, a in voice: i = int(s*SR); vo[i:i+len(a)] += a
vo = sosfiltfilt(butter(2, 75, 'hp', fs=SR, output='sos'), vo)

# music: slow pad (four chords, 8 s each) with sparse plucks, all synthesized here
rng = np.random.default_rng(3); T = np.arange(N)/SR; f = lambda n: 440*2**((n-69)/12)
CH = [[50, 57, 62, 66, 69], [47, 54, 62, 66, 69], [43, 50, 59, 62, 69], [45, 52, 61, 64, 71]]; BAR = 8.0
L = np.zeros(N); R = np.zeros(N)
for k in range(int(DUR/BAR)+1):
    a0 = k*BAR; i0 = int(max(0, a0-1.5)*SR); i1 = min(N, int((a0+BAR+2.0)*SR)); x = T[i0:i1]
    env = np.clip((x-(a0-1.5))/3, 0, 1)*np.clip((a0+BAR+2.0-x)/3.5, 0, 1); env = env**1.5
    for j, n in enumerate(CH[k % 4]):
        for d, pan in ((-.0016, .25), (.0017, .75)):
            w = f(n)*(1+d); s = np.sin(2*np.pi*w*x+j)+.28*np.sin(4*np.pi*w*x+j*2)+.10*np.sin(6*np.pi*w*x)
            s *= env*(.5 if j == 0 else .32)*(1+.15*np.sin(2*np.pi*.11*x+j)); L[i0:i1] += s*(1-pan); R[i0:i1] += s*pan
    for m in range(8):
        if rng.random() < .55:
            a = a0+m*1.0; i = int(a*SR); n = min(N-i, int(3*SR))
            if n <= 0: continue
            y = np.arange(n)/SR; w = f(CH[k % 4][rng.integers(1, 5)]+12); s = np.sin(2*np.pi*w*y)*np.exp(-y*2.2)*np.clip(y/.008, 0, 1)*.33; p = rng.uniform(.25, .75)
            L[i:i+n] += s*(1-p); R[i:i+n] += s*p
for ch in (L, R): ch[:] = sosfilt(butter(2, 1800, 'lp', fs=SR, output='sos'), ch)
for d, g in ((.23, .35), (.41, .25), (.67, .15)):   # simple diffuse echo
    k = int(d*SR); l0, r0 = L.copy(), R.copy(); L[k:] += g*r0[:-k]; R[k:] += g*l0[:-k]
m = max(abs(L).max(), abs(R).max()); L /= m; R /= m
lev = sosfiltfilt(butter(1, 1.2, 'lp', fs=SR, output='sos'), (np.abs(vo) > .01).astype(float)); lev = np.clip(lev*1.6, 0, 1)
duck = .30-.205*lev; fade = np.clip(T/2.5, 0, 1)*np.clip((DUR-T)/4, 0, 1)
mix = np.stack([vo*.95+L*duck*fade, vo*.95+R*duck*fade], 1)
sf.write('mix_raw.wav', mix.astype('float32'), SR); print('duration', DUR, 'peak', abs(mix).max(), len(srt), 'captions')
