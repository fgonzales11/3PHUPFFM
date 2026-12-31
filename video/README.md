# Overview video

Source of the 3PHUPFFM overview film: 5 min 36 s, 1920×1080, 30 fps, narrated and captioned. It covers why the model was built, how it was built, how well it works and how to use it.

Every map, chart and number that comes from the model is drawn from a run of `3phupffm-v0.4.0rc2.pt`, saved under `data/`. The accuracy figures for held-back feeders and the corpus sizes are the ones published in the main and `model/` READMEs. The two narrating voices are synthetic (Kokoro) and the music is generated in `audio.py`.

## Layout

| Path | What it holds |
|---|---|
| `script.py` | Narration, one entry per line: id, voice, caption, spoken form, pause after |
| `tts.py`, `audio.py` | Voice the lines, time them, write `captions.srt`, synthesize the music and mix |
| `export_data.py`, `conv.py` | Run the model and the converter, write `data/*.json` |
| `src/` | The film: a canvas page where `frame(t)` draws the picture at `t` seconds |
| `snippets.py` | Runs the code shown on screen |
| `asr.py` | Transcribes the voiced lines, to catch mispronunciations |
| `shot.cjs`, `render.cjs` | Contact sheets and final frames |

Scenes are timed to the words of the narration (`cue('u2', 'This network')` in `src/lib.js`), so after a script change only the audio and the frames have to be rebuilt.

## Rebuild

Needs Python 3.10+ with the model package installed, Node, and ffmpeg.

```bash
npm install && npx playwright install chromium
```

```bash
pip install kokoro-onnx soundfile scipy sherpa-onnx
```

Put `kokoro-v1.0.onnx` and `voices-v1.0.bin` from the [kokoro-onnx release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0) in `models/`. `asr.py` also needs `sherpa-onnx-whisper-base.en` from the [sherpa-onnx models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) there.

Only if the model or its results changed:

```bash
for part in hero sweep day wall; do python export_data.py $part; done && python conv.py
```

Voice, timeline and mix:

```bash
python tts.py 0 1 && python audio.py
```

```bash
ffmpeg -y -i mix_raw.wav -af "acompressor=threshold=-20dB:ratio=2.2:attack=12:release=180:makeup=2,loudnorm=I=-16:TP=-1.5:LRA=9" -ar 48000 mix.wav
```

Frames, in four parallel slices, then the finished file:

```bash
python build_data.py && mkdir -p seg && for k in 0 1 2 3; do node render.cjs $k 4 30 seg & done; wait
```

```bash
./mux.sh
```

To look at stills without rendering, run `node shot.cjs sheet.jpg 3 .4 14 60 135 262`: output, columns, scale, then times in seconds.

## Copy for the website

The [feeder viewer](../web/README.md) opens on a compact copy with its subtitles beside it. After a change to the film:

```bash
ffmpeg -y -i 3PHUPFFM_overview.mp4 -map 0:v -map 0:a -map_chapters -1 -c:v libx264 -preset slow -tune animation -crf 29 -pix_fmt yuv420p -g 240 -c:a aac -b:a 96k -movflags +faststart ../web/src/app/overview/film.mp4
```

```bash
ffmpeg -y -i captions.srt ../web/src/app/overview/film.vtt && ffmpeg -y -ss 29 -i 3PHUPFFM_overview.mp4 -frames:v 1 -vf scale=1280:-2 -q:v 4 ../web/src/app/overview/poster.jpg
```

## Slide deck

`deck/` turns the key frames into a 27-slide PowerPoint with the narration in the speaker notes. Text, charts and the table are editable; the drawings are pictures. It needs `src/data.js` from `build_data.py`:

```bash
node deck/frames.cjs . deck/parts && node deck/build.cjs deck/parts 3PHUPFFM_key_frames.pptx
```
