# ============================================================
# DOOMENSION | Interactive energy effects
# Developed by JEET BANERJEE (project modifications)
# Upstream copyright and permission notice: see LICENSE.
# ============================================================

"""DOOMENSION interactive energy effects."""
import math
import cv2
import numpy as np
from gestures import fingers_out, hand_size, palm_center, is_open_palm, dist

class DoomPowers:
    def __init__(self):
        self.fists = dict(L=None,R=None)
        self.waves = []
        self.status = ''
    def draw(self, frame, hands, t, color, blocked=False):
        self.status = ''
        if blocked:
            self.fists = dict(L=None,R=None)
            self.waves.clear()
            return
        h,w = frame.shape[:2]
        layer = np.zeros_like(frame)
        aa = cv2.LINE_AA
        def pt(p): return tuple(np.rint(p).astype(int))
        def ring(c,r,th=2): cv2.circle(layer,pt(c),max(1,int(r)),color,th,aa)
        def spark(p,r=2): cv2.circle(layer,pt(p),r,(220,255,220),-1,aa)
        points=[]; labels=[]
        for side,lm in hands.items():
            if lm is None:
                self.fists[side]=None
                continue
            out=fingers_out(lm); size=hand_size(lm); c=palm_center(lm)
            if not any(out[:4]) and not out[4]: self.fists[side]=t
            elif is_open_palm(lm) and self.fists[side] is not None and t-self.fists[side]<0.8:
                self.waves.append((c.copy(),t,size)); self.fists[side]=None
            elif self.fists[side] is not None and t-self.fists[side]>=0.8: self.fists[side]=None
            if out[0] and not any(out[1:]): points.append(lm[8])
            if dist(lm[4],lm[8])<0.28*size and any(out[1:4]):
                center=(lm[4]+lm[8])/2; r=max(12,size*0.43)*(1+0.08*math.sin(t*9))
                ring(center,r,3); ring(center,r*0.72); spark(center,max(3,int(r*.22)))
                for i in range(24):
                    a=t*4+i*math.tau/24
                    p=center+np.array([math.cos(a),math.sin(a)])*r*(1.2+0.2*math.sin(i*3+t*5))
                    spark(p,2 if i%3 else 3)
                labels.append('ENERGY ORB')
        if len(points)==2:
            a,b=points; delta=b-a; length=float(np.linalg.norm(delta)); normal=np.array([-delta[1],delta[0]])/max(length,1)
            rng=np.random.default_rng(int(t*22))
            for j in range(3):
                pts=[a]+[a+delta*k/14+normal*rng.uniform(-1,1)*min(32,length*.12)*math.sin(math.pi*k/14) for k in range(1,14)]+[b]
                cv2.polylines(layer,[np.rint(pts).astype(np.int32)],False,color,3 if j==0 else 1,aa)
            spark(a,5); spark(b,5); labels.append('DOOM LIGHTNING')
        self.waves=[v for v in self.waves if t-v[1]<0.85][-8:]
        for c,start,size in self.waves:
            age=(t-start)/0.85; r=size*(0.5+age*5)
            tint=tuple(int(v*(1-age)) for v in color)
            cv2.circle(layer,pt(c),max(1,int(r)),tint,3,aa)
            cv2.circle(layer,pt(c),max(1,int(r*.78)),tint,1,aa)
            labels.append('SHOCKWAVE')
        if labels:
            glow=cv2.GaussianBlur(layer,(0,0),7)
            cv2.add(frame,glow,dst=frame); cv2.add(frame,layer,dst=frame)
            self.status=' / '.join(dict.fromkeys(labels))
