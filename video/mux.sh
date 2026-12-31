#!/usr/bin/env bash
# Join the rendered slices and add the sound, the captions and the chapters.
set -euo pipefail
cd "$(dirname "$0")"
out=${1:-3PHUPFFM_overview.mp4}
ls seg/seg_*.mp4 | sort -V | sed "s|^seg/\(.*\)|file '\1'|" > seg/list.txt
python3 - > seg/meta.txt <<'P'
import json
t = json.load(open('data/timeline.json')); L = t['lines']
c = [('Opening', 0), ('Why it was built', L['w1']['s']), ('How it was built', L['b0']['s']), ('How well it works', L['r1']['s']), ('How to use it', L['u0']['s']), ('All open', L['c1']['s']), ('', t['dur'])]
print(';FFMETADATA1\ntitle=3PHUPFFM overview')
for (n, a), (_, b) in zip(c, c[1:]): print(f'[CHAPTER]\nTIMEBASE=1/1000\nSTART={int(a*1000)}\nEND={int(b*1000)}\ntitle={n}')
P
ffmpeg -y -loglevel error -f concat -safe 0 -i seg/list.txt -i mix.wav -i captions.srt -i seg/meta.txt \
  -map 0:v -map 1:a -map 2:s -map_metadata 3 -map_chapters 3 -c:v copy -c:a aac -b:a 192k -c:s mov_text \
  -metadata:s:s:0 language=eng -metadata:s:a:0 language=eng -disposition:s:0 0 -movflags +faststart "$out"
