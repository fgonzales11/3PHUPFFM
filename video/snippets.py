# run the code shown on screen, read from scenes_c.js (Hub download replaced by the identical bundled file)
import sys, re, types, os; from pathlib import Path; HERE=Path(__file__).resolve().parent; REPO=HERE.parent
sys.path[:0]=[str(REPO/'model'),str(REPO)]; os.chdir(REPO/'networks/examples')
hub=types.ModuleType('huggingface_hub'); hub.hf_hub_download=lambda repo,f:(print('hub file:',repo,f),str(REPO/'model/checkpoints'/f))[1]; sys.modules['huggingface_hub']=hub
import numpy as np, json; src=open(HERE/'src/scenes_c.js').read()
U=lambda b:[x.replace("\\'","'") for x in re.findall(r"'((?:[^'\\]|\\.)*)'",b)]
c1=U(re.search(r"const CODE1 = \[(.*?)\];",src).group(1)); c1b=U(re.search(r"const CODE1B = \[(.*?)\];",src).group(1)); G={'np':np}
exec('\n'.join(c1+c1b),G); print('predict.py ok: p',G['out']['p_converge'],'V',G['out']['V'].shape)
D=json.load(open(HERE/'data/day.json')); G.update(load_profile=[D[36]['load']],solar_profile=[D[36]['pv']])
for f in ('stress.py','settle.py','day.py'):
    c='\n'.join(U(re.search(r"code\('"+re.escape(f)+r"', \[(.*?)\], t,",src).group(1))); c=c.replace('np.arange(1, 5.01, 0.125)','[3.375, 3.5]')
    print('---',f); exec(c,G)
print('settled',G['done']['settled'],G['done']['state']); print('day 18:00 min', abs(G['out']['V'][G['feeder'].monitored]).min(), D[36]['lo'])
