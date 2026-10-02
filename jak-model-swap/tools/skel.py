import numpy as np
NAMES="""align prejoint main upper_body chest neckA neckB MhairA MhairB Learbase Learmid Rearbase Rearmid Lshould Larm Lforarm sk_lhand handLStrapTopTop handLStrapTopMid Rshould Rarm Rforarm sk_rhand handRStrapTopTop handRStrapTopMid hips Lthigh Lknee Lankle ankleLStrap Rthigh Rknee Rankle ankleRStrap shirtLthigh shirtRthigh mouth browL browR lthumA lthumB lindA lindB lmidA lmidB lringA lringB lpinkA lpinkB handLStrapBotTop handLStrapBotMid rthumA rthumB rindA rindB rmidA rmidB rringA rringB rpinkA rpinkB handRStrapBotTop handRStrapBotMid LshoulderPad collarL collarR packStrapTop packStrapMid Lball LbigToe Ltoes footLStrap Rball RbigToe Rtoes footRStrap pantsRthigh pantsRknee pantsLthigh pantsLknee belt eyeL eyeR""".split()
POS=np.array([[0,0,0],[0,0,0],[0,1.442,0],[0,1.687,0],[0,2.072,0],[0,2.198,0.056],[0,2.31,0.056],[0,2.632,0.056],[0.027,2.942,-0.027],
[0.161,2.622,0.14],[0.398,2.742,-0.088],[-0.161,2.622,0.14],[-0.398,2.742,-0.088],
[0.224,2.037,-0.07],[0.364,2.037,-0.07],[0.854,2.037,-0.068],[1.273,2.037,-0.033],[1.321,2.056,-0.092],[1.491,2.1,-0.101],
[-0.224,2.037,-0.07],[-0.364,2.037,-0.07],[-0.854,2.037,-0.068],[-1.273,2.037,-0.033],[-1.321,2.056,-0.092],[-1.491,2.1,-0.101],
[0,1.442,0],[0.14,1.302,0],[0.192,0.709,0.016],[0.242,0.138,-0.05],[0.279,0.411,-0.117],[-0.14,1.302,0],[-0.192,0.709,0.016],[-0.242,0.138,-0.05],[-0.279,0.411,-0.117],
[0.14,1.302,0],[-0.14,1.302,0],[0,2.338,0.172],[0.175,2.562,0.315],[-0.175,2.562,0.315],
[1.338,2.021,0.042],[1.337,2.0,0.094],[1.475,2.052,0.054],[1.601,2.052,0.053],[1.479,2.053,0.005],[1.605,2.053,0.004],[1.476,2.054,-0.044],[1.581,2.056,-0.044],[1.473,2.055,-0.088],[1.564,2.055,-0.089],[1.321,2.056,-0.092],[1.498,2.08,-0.131],
[-1.338,2.021,0.042],[-1.337,2.0,0.094],[-1.475,2.052,0.054],[-1.601,2.052,0.052],[-1.479,2.053,0.005],[-1.605,2.051,0.004],[-1.476,2.054,-0.044],[-1.581,2.056,-0.044],[-1.473,2.055,-0.088],[-1.564,2.055,-0.088],[-1.321,2.056,-0.092],[-1.498,2.08,-0.131],
[0.224,2.037,-0.07],[0.151,2.328,0.025],[-0.151,2.328,0.025],[0.003,2.002,-0.373],[-0.066,1.897,-0.37],
[0.24,-0.002,0.23],[0.143,0.038,0.243],[0.354,0.033,0.221],[0.395,0.053,0.074],[-0.254,-0.001,0.23],[-0.158,0.039,0.247],[-0.368,0.035,0.217],[-0.401,0.057,0.068],
[-0.14,1.302,0],[-0.192,0.709,0.016],[0.14,1.302,0],[0.192,0.709,0.016],[0.077,1.585,-0.086],[0.084,2.485,0.229],[-0.084,2.485,0.229]],float)
assert len(NAMES)==83==len(POS)
J={n:i for i,n in enumerate(NAMES)}
PAR={'prejoint':'align','main':'prejoint','upper_body':'main','chest':'upper_body','neckA':'chest','neckB':'neckA','MhairA':'neckB','MhairB':'MhairA',
'Learbase':'neckB','Learmid':'Learbase','Rearbase':'neckB','Rearmid':'Rearbase','mouth':'neckB','browL':'neckB','browR':'neckB','eyeL':'neckB','eyeR':'neckB',
'collarL':'chest','collarR':'chest','packStrapTop':'chest','packStrapMid':'packStrapTop','hips':'main','belt':'hips'}
for s,l in (('L','l'),('R','r')):
    PAR.update({f'{s}should':'chest',f'{s}arm':f'{s}should',f'{s}forarm':f'{s}arm',f'sk_{l}hand':f'{s}forarm',
      f'hand{s}StrapTopTop':f'sk_{l}hand',f'hand{s}StrapTopMid':f'hand{s}StrapTopTop',f'hand{s}StrapBotTop':f'sk_{l}hand',f'hand{s}StrapBotMid':f'hand{s}StrapBotTop',
      f'{s}thigh':'hips',f'{s}knee':f'{s}thigh',f'{s}ankle':f'{s}knee',f'ankle{s}Strap':f'{s}knee',f'shirt{s}thigh':'hips',
      f'pants{s}thigh':'hips',f'pants{s}knee':f'pants{s}thigh',f'{s}ball':f'{s}ankle',f'{s}bigToe':f'{s}ball',f'{s}toes':f'{s}ball',f'foot{s}Strap':f'{s}ankle'})
    for fg in ('thum','ind','mid','ring','pink'):
        PAR[f'{l}{fg}A']=f'sk_{l}hand'; PAR[f'{l}{fg}B']=f'{l}{fg}A'
PAR['LshoulderPad']='Lshould'
assert all(n in PAR for n in NAMES[1:])
def R(axis,deg):
    a=np.array(axis,float); a/=np.linalg.norm(a); t=np.radians(deg); K=np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]])
    return np.eye(3)+np.sin(t)*K+(1-np.cos(t))*K@K
def globals_(rots):
    """rots: name->3x3 rotation about the joint (world-axis, rest frame). returns per-joint 4x4 skinning matrices"""
    G=[None]*83
    for i,n in enumerate(NAMES):
        L=np.eye(4); r=rots.get(n,np.eye(3)); p=POS[i]
        L[:3,:3]=r; L[:3,3]=p-r@p
        G[i]=L if i==0 else G[J[PAR[n]]]@L
    return np.array(G)
def apply(P,Jn,W,G):
    out=np.zeros_like(P,dtype=float); Ph=np.c_[P,np.ones(len(P))]
    for k in range(4):
        M=G[Jn[:,k].astype(int)]
        out+=W[:,k,None]*np.einsum('nij,nj->ni',M,Ph)[:,:3]
    return out
