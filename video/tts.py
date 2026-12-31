import sys, soundfile as sf, os; sys.path.insert(0,'.')
from script import LINES
from kokoro_onnx import Kokoro
k,n=int(sys.argv[1]),int(sys.argv[2]); os.makedirs('wav',exist_ok=True)
import onnxruntime as rt
so=rt.SessionOptions(); so.intra_op_num_threads=1
m=Kokoro.from_session(rt.InferenceSession('models/kokoro-v1.0.onnx',so),'models/voices-v1.0.bin')
only=sys.argv[3].split(',') if len(sys.argv)>3 else None
for i,(id,v,cap,say,_) in enumerate(LINES):
    if i%n!=k or (only and id not in only): continue
    a,sr=m.create(say or cap,voice=v,speed=.97 if v[0]=='a' and v[1]=='f' else 1.0,lang='en-us'); sf.write(f'wav/{id}.wav',a,sr)
