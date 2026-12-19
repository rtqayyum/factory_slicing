"""Verify first-certification timing against hand-calculated one-part FIFO traces."""
from pathlib import Path
import tempfile
import numpy as np
from run import load_engine


def one(engine,scores,cutoff,mask,deadline,loss_view=None):
    arrived=np.zeros(1,'float64')
    scores=np.array(scores,'int32')
    success=np.ones(5,'uint8')
    if loss_view is not None: success[loss_view]=0
    counts=np.zeros(10,'int64')
    states=np.zeros(1,'uint8')
    when=np.full(1,np.nan)
    charged=np.zeros(1,'int32')
    err=engine(1,0,deadline,32,True,cutoff,arrived,scores,np.zeros(5,'float64'),success,np.zeros(1,'uint8'),
               np.array([mask],'int32'),np.array([-1.]),counts,states,when,charged)
    assert not err
    return int(states[0]),float(when[0]),int(charged[0])


def main():
    # Five simultaneous zero-compute reports serialize in camera order at 0.212 ms each;
    # delivery follows their final bit by 1 ms. A reliable 32-byte poll takes 0.128 ms.
    cases=[
        ([0]*5,12,31,10,None,1,2.060,265),              # last of five needed to release
        ([0]*5,615,31,10,None,1,1.636,265),             # three reports certify an early release
        ([20,0,0,0,0],12,31,10,None,2,1.212,265),      # one high score certifies a hold
        ([0]*5,12,31,10,0,0,10.,265),                  # an erased score incurs bytes and a timeout
        ([0]*5,12,1,10,None,1,3.188,297),              # feedback, serialized poll, four more scores
        ([20,0,0,0,0],12,1,10,None,2,1.212,53),       # first-view hold suppresses poll
        ([0]*5,12,1,1.3,None,0,1.3,53),               # second-wave poll could never fit
    ]
    with tempfile.TemporaryDirectory() as td:
        engine=load_engine(Path(td))
        for scores,cut,mask,deadline,loss,state,when,charged in cases:
            got=one(engine,scores,cut,mask,deadline,loss)
            assert got[0]==state and np.isclose(got[1],when,atol=1e-12) and got[2]==charged,(scores,mask,got)
    print(f'{len(cases)} analytical event traces passed.')


if __name__=='__main__':
    main()
