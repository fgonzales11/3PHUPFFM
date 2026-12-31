import sys, sherpa_onnx, soundfile as sf, numpy as np; sys.path.insert(0,'.')
from script import LINES
from scipy.signal import resample_poly
d='models/sherpa-onnx-whisper-base.en/base.en-'; k,n=int(sys.argv[1]),int(sys.argv[2])
r=sherpa_onnx.OfflineRecognizer.from_whisper(encoder=d+'encoder.int8.onnx',decoder=d+'decoder.int8.onnx',tokens=d+'tokens.txt',num_threads=1)
for i,l in enumerate(LINES):
    if i%n==k:
        a,sr=sf.read(f'wav/{l[0]}.wav',dtype='float32'); a=resample_poly(a,2,3).astype('float32'); s=r.create_stream(); s.accept_waveform(16000,a); r.decode_stream(s)
        print(f'{i:02d} {l[0]:4s} {len(a)/16000:5.1f}s {s.result.text.strip()}')
