"""Independent dense NumPy reference for distributed_qaoa.c (n <= 14)."""
import argparse, json, math
import numpy as np

def graph(n):
    return [(i,(i+1)%n,1.0+(i%5)/4.0) for i in range(n)] + [(i,i+n//2,1.5+(i%3)/3.0) for i in range(n//2)]

def is_triangle_free(n):
    adj = [set() for _ in range(n)]
    for u, v, _ in graph(n):
        adj[u].add(v); adj[v].add(u)
    return not any(v in adj[w] for u in range(n) for v in adj[u] for w in adj[u] if v != w)

def analytic_p1_expectation(n, gamma, beta):
    """Exact p=1 expectation for this triangle-free weighted graph."""
    if not is_triangle_free(n):
        raise ValueError("analytic formula requires a triangle-free graph")
    es = graph(n); total = 0.0
    for u, v, w in es:
        pu = pv = 1.0
        for a, b, z in es:
            if (a == u and b != v) or (b == u and a != v): pu *= math.cos(gamma*z)
            if (a == v and b != u) or (b == v and a != u): pv *= math.cos(gamma*z)
        total += w * (0.5 + math.sin(4*beta)*math.sin(gamma*w)*(pu + pv)/4.0)
    return total
def run(n, gamma, beta, layers):
    if not isinstance(n, (int, np.integer)) or n < 8 or n > 14 or n % 2:
        raise ValueError("n must be even and 8..14")
    if not isinstance(layers, (int, np.integer)) or layers < 1 or layers > 2:
        raise ValueError("layers must be an integer in 1..2")
    if not all(map(math.isfinite, (gamma, beta))):
        raise ValueError("gamma and beta must be finite")
    a=np.ones(1<<n,dtype=np.complex128)/math.sqrt(1<<n)
    bits=np.arange(1<<n,dtype=np.uint64)
    es=graph(n)
    for _ in range(layers):
        phase=np.zeros_like(a.real)
        for u,v,w in es: phase += w*(((bits>>u) ^ (bits>>v)) & 1)
        a *= np.exp(-1j*gamma*phase)
        for q in range(n):
            stride=1<<q
            for base in range(0,len(a),2*stride):
                x=a[base:base+stride].copy(); y=a[base+stride:base+2*stride].copy()
                c,s=math.cos(beta),-1j*math.sin(beta)
                a[base:base+stride]=c*x+s*y; a[base+stride:base+2*stride]=s*x+c*y
    prob=np.abs(a)**2
    obj=sum(w*float(prob[(((bits>>u) ^ (bits>>v)) & 1).astype(bool)].sum()) for u,v,w in es)
    tw=sum(w for _,_,w in es)
    return {"reference":"numpy", "n":n, "layers":layers, "objective":obj,
            "uniform_half_weight":0.5*tw, "norm":float(prob.sum()),
            "probabilities":prob.tolist()}
if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("n",type=int); p.add_argument("gamma",type=float); p.add_argument("beta",type=float); p.add_argument("layers",type=int,nargs="?",default=1)
    print(json.dumps(run(**vars(p.parse_args())),sort_keys=True))
