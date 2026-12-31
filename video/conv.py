"""Convert the small OpenDSS feeder and predict it, for the 'bring your own network' scene."""
import sys,json; from pathlib import Path; HERE=Path(__file__).resolve().parent; REPO=HERE.parent; sys.path[:0]=[str(REPO/'model'),str(REPO)]
import numpy as np
from threephupffm.smartds import load_smartds, read_network
from threephupffm.model import ThreePhaseUPFFM
from threephupffm.inference import predict
import warnings; warnings.simplefilter('ignore'); from networks.converter import convert; net=convert(str(HERE/'dss/Master.dss')); f=load_smartds(net)
m,_=ThreePhaseUPFFM.load(str(REPO/'model/checkpoints/3phupffm-v0.4.0rc2.pt')); o=predict(m,f,f.baseline_powers,f.baseline_source)
b=f.buses; rows=[(str(n),int(p),float(net['case_vm_pu'].loc[(i,p)]),float(abs(o['V'][t]))) for i,p,n,t in zip(b['bus_index'],b['bus_phase'],b['bus_name'],b['bus_terminal']) if t>=0 and p>0]
json.dump(dict(p=o['p_converge'],rows=rows,reg=f.saved_state.tap.tolist(),cap=f.saved_state.cap.tolist(),n=f.n),open(HERE/'data/conv.json','w'))
print(o['p_converge'],f.n,f.saved_state,max(abs(a-c) for _,_,a,c in rows)); [print(r) for r in rows]
