"""Time five TCP workers and one station on identical held-out JPEGs."""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, wait, FIRST_COMPLETED
from hashlib import sha256
import json
import multiprocessing as mp
import platform
import random
import socket
import struct
from time import perf_counter_ns
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from vision import features

COMMAND=struct.Struct("!IB")
HEADER=struct.Struct("!II")
DEADLINE_MS=10
ARMS=("eager_scores","staged_scores","server_serial","server_parallel")

def read_frame(sock, n):
    data=bytearray()
    while len(data)<n:
        block=sock.recv(n-len(data))
        if not block:
            raise EOFError("incomplete socket frame")
        data.extend(block)
    return bytes(data)

def score(buf, model):
    x,_=features(np.frombuffer(buf,dtype=np.uint8))
    return int(np.rint(255*model.predict_proba(x.reshape(1,-1))[0,1]))

def camera(view,port,images,products,models):
    with threadpool_limits(limits=1), socket.create_connection(("127.0.0.1",port),timeout=30) as sock:
        sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
        sock.sendall(bytes([view]))
        while True:
            i,image_mode=COMMAND.unpack(read_frame(sock,COMMAND.size))
            if i==0xffffffff:
                return
            b=images[i][view]
            data=b if image_mode else bytes([score(b,models[products[i],view])])
            sock.sendall(HEADER.pack(i,len(data))+data)

def set_station_models(models):
    global station_models
    station_models=models

def process_score(buf,product,view):
    return score(buf,station_models[product,view])

def obtain(sock,i,view,arm,model,station_pool=None,product=None):
    jpeg=arm.startswith("server")
    sock.sendall(COMMAND.pack(i,jpeg))
    rid,n=HEADER.unpack(read_frame(sock,HEADER.size))
    assert rid==i
    buf=read_frame(sock,n)
    rx=perf_counter_ns()
    if arm=="server_processes":
        val=station_pool.submit(process_score,buf,product,view).result()
    elif arm=="server_parallel":
        val=score(buf,model)
    else:
        val=buf if jpeg else buf[0]
    return view,val,n,rx

def trial(i,arm,socks,pool,models,cut,product,station_pool=None):
    if cut == 0:
        return dict(release=0,disposition="hold",first_certificate_ms=0.,drain_ms=0.,second_wave_ms=None,requested=0,received_by_deadline=0,payload_B=0,app_B=0), {}
    staged=arm=="staged_scores"
    opened=not staged
    seen=0
    total=0
    fired=None
    action=None
    elapsed_confirm=None
    deadline_scores=0
    deadline_s=0
    nbytes=0
    pending={}
    scores={}
    started=perf_counter_ns()
    def launch(js):
        for j in js:
            f=pool.submit(obtain,socks[j],i,j,arm,models[product,j],station_pool,product)
            pending[f]=j
    launch([0,1] if staged else range(5))
    while pending or not opened:
        now=perf_counter_ns()
        dt=(now-started)/1e6
        if staged and not opened and (not pending or dt>=7.5):
            opened=True
            if action is None and dt<DEADLINE_MS and total<cut<=total+255*(5-seen):
                fired=dt
                launch([2,3,4])
        if not pending:
            break
        timeout=max(0,(7.5-dt)/1000) if not opened else None
        ready,_=wait(pending,timeout=timeout,return_when=FIRST_COMPLETED)
        for f in sorted(ready,key=lambda a:a.result()[3]):
            v,val,n,rx=f.result()
            if arm=="server_serial":
                val=score(val,models[product,v])
            del pending[f]
            assert v not in scores
            scores[v]=val
            nbytes+=n
            seen+=1
            total+=val
            now_ms=(perf_counter_ns()-started)/1e6
            if now_ms<=DEADLINE_MS:
                deadline_scores+=1
                deadline_s+=val
            if elapsed_confirm is None and (total>=cut or total+255*(5-seen)<cut):
                elapsed_confirm=now_ms
                if now_ms<=DEADLINE_MS:
                    action="hold" if total>=cut else "release"
    drain=(perf_counter_ns()-started)/1e6
    release=(deadline_s+255*(5-deadline_scores)<cut)
    assert release==(action=="release")
    return dict(release=int(release),disposition=action or "timeout_hold",first_certificate_ms=elapsed_confirm,
                drain_ms=drain,second_wave_ms=fired,requested=seen,received_by_deadline=deadline_scores,
                payload_B=nbytes,app_B=nbytes+(HEADER.size+COMMAND.size)*seen),scores

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study",type=Path,required=True)
    ap.add_argument("--images",type=Path,required=True)
    ap.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument("--per-product",default=200,type=int)
    ap.add_argument("--repeats",default=3,type=int)
    ap.add_argument("--process-comparison",action="store_true",help="Compare five worker processes at each placement, with matched eager requests.")
    args=ap.parse_args()
    arms_run=("eager_scores","server_processes") if args.process_comparison else ARMS
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    m=pd.read_csv(args.study/'manifest.csv')
    d=m.loc[m.stage=='test'].copy()
    assert not d.empty
    d['order_key']=[sha256(f"fresh-five-host-v1|{p}|{uid}".encode()).hexdigest()
                    for p,uid in zip(d['product'],d['idx'])]
    d=(d.sort_values("order_key").groupby("product",sort=True).head(args.per_product)
       .sort_values(["product","order_key"]).reset_index(drop=True))
    cfg=pd.read_csv(args.study/'cutoffs.csv')
    methodcol='method' if 'method' in cfg else 'model'
    cfg=cfg[cfg.selected.astype(str).str.lower().isin(['1','true'])].set_index('product')
    assert cfg.index.is_unique
    with ZipFile(args.images) as z:
        im=[[z.read(f"{idx}/{v}.jpg") for v in range(5)] for idx in d.idx]
    models={};checks={}
    for p in d['product'].unique():
        for v in range(5):
            modelpath=args.study/'models'/f"{p}_{v}_{cfg.at[p,methodcol]}.joblib"
            models[p,v]=joblib.load(modelpath)
            checks[modelpath.name]=sha256(modelpath.read_bytes()).hexdigest()
    products=d['product'].tolist()
    with threadpool_limits(limits=1):
        ref=np.array([[score(im[i][v],models[p,v]) for v in range(5)] for i,p in enumerate(products)])
    cutcol='threshold' if 'threshold' in cfg else 'cutoff'
    cuts=d['product'].map(cfg[cutcol]).astype(int).to_numpy()
    assert (cuts>=0).all()
    rows=[];workers=[];socks={}
    station_pool=None
    if args.process_comparison:
        station_pool=ProcessPoolExecutor(5,mp_context=mp.get_context('fork'),
                                         initializer=set_station_models,initargs=(models,))
        for v in range(5):
            station_pool.submit(process_score,im[0][v],products[0],v).result()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1",0));listener.listen(5);listener.settimeout(30)
        process=mp.get_context('fork').Process
        for v in range(5):
            w=process(target=camera,args=(v,listener.getsockname()[1],im,products,models))
            w.start();workers.append(w)
        try:
            for _ in range(5):
                s,_=listener.accept();s.settimeout(30);s.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
                socks[read_frame(s,1)[0]]=s
            with ThreadPoolExecutor(max_workers=5) as pool:
                warm=d.groupby('product').head(2).index
                for i in warm:
                    for arm in arms_run: trial(i,arm,socks,pool,models,cuts[i],products[i],station_pool)
                rng=random.Random(943071)
                jobs=[(i,r) for i in range(len(d)) for r in range(args.repeats)]
                rng.shuffle(jobs)
                for i,r in jobs:
                    arms=list(arms_run);rng.shuffle(arms)
                    for arm in arms:
                        outrow,obs=trial(i,arm,socks,pool,models,cuts[i],products[i],station_pool)
                        assert all(ref[i,v]==q for v,q in obs.items())
                        fullpass=int(ref[i].sum()<cuts[i])
                        assert not outrow["release"] or fullpass
                        rows.append(dict(idx=d.idx.iat[i],product=products[i],bad=int(d.bad.iat[i]),
                                         rep=r,arm=arm,reference=fullpass,threshold=cuts[i],**outrow))
        finally:
            for s in socks.values():
                try:s.sendall(COMMAND.pack(0xffffffff,0))
                except OSError:pass
                s.close()
            for w in workers:
                w.join(timeout=4)
                if w.is_alive():w.terminate();w.join()
    if station_pool is not None:
        station_pool.shutdown()
    assert all(w.exitcode==0 for w in workers)
    trials=pd.DataFrame(rows)
    trials.to_csv(out/'host_trials.csv.gz',index=False)
    summ=[]
    for (p,arm),g in trials.groupby(['product','arm']):
        intact=g[g.bad==0];defects=g[g.bad==1]
        summ.append(dict(product=p,arm=arm,parts=g.idx.nunique(),trials=len(g),intact_parts=intact.idx.nunique(),
          defective_parts=defects.idx.nunique(),intact_yield=intact.release.mean(),escape=defects.release.mean(),
          timeouts=(g.disposition=='timeout_hold').mean(),messages=g.requested.mean(),bytes_app=g.app_B.mean(),
          p50_drain=g.drain_ms.median(),p95_drain=g.drain_ms.quantile(.95),p95_certificate_where_observed=g.first_certificate_ms.quantile(.95)))
    pd.DataFrame(summ).to_csv(out/'host_summary.csv',index=False)
    d[['idx','product','order_key','bad']].to_csv(out/'host_sample.csv',index=False)
    info=dict(architecture=platform.machine(),kernel=platform.release(),cpu_visible=sorted(os.sched_getaffinity(0)),
              start='station submits request for already encoded captured JPEGs',deadline_ms=10,
              frame_overhead_B_per_request=COMMAND.size,reply_overhead_B=HEADER.size,model_sha256=checks)
    (out/'host_environment.json').write_text(json.dumps(info,indent=2)+'\n')
    print('Verified',len(trials),'paired trials across',len(d),'items.')

if __name__=="__main__":main()
