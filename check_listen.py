import numpy as np
from listen_qc import candidates, SR
t=np.arange(SR)/SR
tone=.1*np.sin(2*np.pi*220*t)
sil=np.zeros(8000)
for gap in (20,40,80,140,160):
 ev=candidates(np.r_[sil,tone[:2560],sil[:16*gap],tone,sil])
 assert '짧은' in str(ev),ev
part=.1*np.sin(2*np.pi*(220*t+2500*t*t))[:2560]
ev=candidates(np.r_[sil,part,part,tone,sil])
print(ev[:3])
assert '반복' in str(ev)
rough=tone.copy()
rough[8000:9600]=np.random.default_rng(2).normal(0,.0707,1600)
ev=candidates(rough)
print(ev[:3])
assert '음색' in str(ev)
for x in (tone,sil):
 assert not candidates(x)
