import json; D={k:json.load(open(f'data/{k}.json')) for k in ('timeline','hero','sweep','day','wall','conv')}
open('src/data.js','w').write('window.DATA='+json.dumps(D,separators=(',',':'))+';')
