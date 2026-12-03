import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
OUT=Path(__file__).resolve().parent
lo=np.array([50,150,2,10]); hi=np.array([150,250,10,60]); base=np.array([274.15,457])
def evaluate(x):
 v,t,p,m=x.T; h=600/v+m/60+.2; q=.35*(t-150)/100+.25*(p-2)/8+.4*(m-10)/50
 return np.c_[(8+.0018*v*v+.09*(t-150)+.7*(p-2))*h+.035*(t-150),60*h],np.maximum(0,.55-q)+np.maximum(0,v-80-70*q)/70

def archive(x):
 f,c=evaluate(x); ids=np.where(c<=1e-10)[0]; ids=ids[np.lexsort((f[ids,1],f[ids,0]))]; keep=[]; best=np.inf
 for i in ids:
  if f[i,1]<best: keep.append(i); best=f[i,1]
 return x[keep]
def hv(x):
 f=evaluate(x)[0]/base; f=f[np.argsort(f[:,0])]; last=1.4; h=0
 for e,t in f:
  if e<1.2 and t<last: h+=(1.2-e)*(last-t); last=t
 return h

def run(seed):
 r=np.random.default_rng(seed); n=64; z=r.random((n,4)); vel=np.zeros_like(z); p=z.copy(); a=archive(lo+z*(hi-lo)); hist=[hv(a)]
 for _ in range(180):
  # Leaders sampled across the archive; genetic arithmetic crossover on 20% of particles.
  g=(a[r.integers(len(a),size=n)]-lo)/(hi-lo) if len(a) else p
  vel=.7298*vel+1.49*r.random(z.shape)*(p-z)+1.49*r.random(z.shape)*(g-z)
  y=np.clip(z+vel,0,1); mask=r.random(n)<.2; alpha=r.random((n,1)); y[mask]=(alpha*y+(1-alpha)*p[r.permutation(n)])[mask]
  mut=r.random(y.shape)<.05; y=np.clip(y+mut*r.normal(0,.05,y.shape),0,1)
  f,c=evaluate(lo+y*(hi-lo)); fp,cp=evaluate(lo+p*(hi-lo)); dom=(f<=fp).all(1)&(f<fp).any(1); rev=(fp<=f).all(1)&(fp<f).any(1)
  take=(c<cp)|((c==cp)&(dom|(~rev&(r.random(n)<.5)))); p[take]=y[take]; z=y
  a=archive(np.vstack([a,lo+z*(hi-lo)])); hist.append(hv(a))
 return a,hist
if __name__=='__main__':
 runs=[run(s) for s in range(2026,2031)]; a=archive(np.vstack([x for x,h in runs])); f=evaluate(a)[0]; j=(f/base).mean(1); ids=[f[:,0].argmin(),j.argmin(),f[:,1].argmin()]; rows=[]
 for i in ids:
  v,t,p,m=a[i]; q=.35*(t-150)/100+.25*(p-2)/8+.4*(m-10)/50; rows.append([*a[i],q,*f[i],j[i]])
 np.savetxt(OUT/'frente.csv',np.c_[a,f],delimiter=',',header='v,temperatura,presion,tratamiento,E,T',comments=''); stats=[[len(x),h[0],h[-1],*evaluate(x)[0].min(0)] for x,h in runs]; (OUT/'resultados.json').write_text(json.dumps({'rows':rows,'stats':stats,'count':len(a)},indent=2));
 plt.scatter(f[:,1],f[:,0],s=9,label='MOPSO híbrido'); plt.scatter(457,274.15,marker='D',label='Base'); plt.scatter(325.8,255.98,marker='x',label='DE'); plt.scatter(324.37,257.68,marker='+',label='NSGA-II'); plt.xlabel('Tiempo (min)'); plt.ylabel('Energía (kWh)'); plt.legend(); plt.tight_layout(); plt.savefig(OUT/'pareto.png',dpi=180); plt.close()
 for s,(_,h) in zip(range(2026,2031),runs): plt.plot(h,label=str(s))
 plt.xlabel('Iteración'); plt.ylabel('Hipervolumen normalizado'); plt.legend(); plt.tight_layout(); plt.savefig(OUT/'hv.png',dpi=180)
