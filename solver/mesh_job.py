import os,re,json,gzip,time,hashlib,subprocess,tempfile,traceback
import numpy as np, gmsh
import xml.etree.ElementTree as ET
from scipy.spatial import cKDTree
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

log=[]
kdf=lambda salt:AESGCM(hashlib.pbkdf2_hmac('sha256',''.join(os.environ['SOLVER_KEY'].split()).encode(),salt,200000,32))

def is_mag(q): return any(float(m.get('NI',0) or 0) or float(m.get('Br',0) or 0) for m in q['mats'])
def is_ac(q): return any(b['type']=='psrc' for b in q['bcs'])

def mesh(q):
    gmsh.initialize(); gmsh.option.setNumber('General.Terminal',1)
    def build(heal,alg):
        gmsh.clear(); occ=gmsh.model.occ; parts=[]
        for i,br in enumerate(q['breps']):
            open(f'p{i}.brep','w').write(br)
            t=[x for x in occ.importShapes(f'p{i}.brep') if x[0]==3]
            assert t,f'part {i+1} is not a closed solid'
            parts.append(t)
        if heal: occ.healShapes(); occ.synchronize(); assert len(parts)==1,'healing needs a single part'; parts=[occ.getEntities(3)]
        flat=[x for t in parts for x in t]
        mag=is_mag(q); air=[]; far=[]
        if mag:
            # air box around the parts; far-field condition on its outer faces
            bb=np.array([occ.getBoundingBox(*x) for x in flat]); lo=bb[:,:3].min(0); hi=bb[:,3:].max(0)
            pad=float(q.get('air') or 1.5)*float((hi-lo).max()); lo,hi=lo-pad,hi+pad
            box=occ.addBox(*lo,*(hi-lo))
            _,mp=occ.fragment([(3,box)],flat); it=iter(mp[1:])
            air=[g for d,g in mp[0] if d==3]
            parts=[[y for _ in t for y in next(it)] for t in parts]
            air=[g for g in air if g not in {v for t in parts for d,v in t}]
        elif len(flat)>1 and not q.get('contact'):
            _,mp=occ.fragment(flat[:1],flat[1:]); it=iter(mp)
            parts=[[y for _ in t for y in next(it)] for t in parts]
        occ.synchronize()
        used=set()
        for i,t in enumerate(parts):
            v=[g for d,g in t if d==3 and g not in used]; used.update(v)
            assert v,f'part {i+1} lies completely inside another part'
            gmsh.model.addPhysicalGroup(3,v,i+1)
        if mag:
            assert air,'air box failed'
            gmsh.model.addPhysicalGroup(3,air,len(parts)+1)
        surf=[s for _,s in gmsh.model.getEntities(2)]
        on={s:set() for s in surf}; faces=[set() for _ in q['bcs']]
        for n,bc in enumerate(q['bcs']):
            for pts in bc['faces']:
                score={}
                for s in surf:
                    c=gmsh.model.getClosestPoint(2,s,pts)[0]
                    d=np.linalg.norm(np.reshape(c,(-1,3))-np.reshape(pts,(-1,3)),axis=1)
                    inside=np.array([gmsh.model.isInside(2,s,c[3*j:3*j+3])>0 for j in range(len(d))])
                    score[s]=np.where(inside,d,1e30)
                M=np.array([score[s] for s in surf])
                for j,k in enumerate(M.argmin(0)):
                    if M[k,j]<max(0.05,min(float(q['h'])*0.2,1.0)): on[surf[k]].add(n); faces[n].add(surf[k])
            assert faces[n],f'condition {n+1}: picked face not found'
        fl=[g for i,m in enumerate(q['mats']) if m.get('fl') for g in gmsh.model.getEntitiesForPhysicalGroup(3,i+1)]
        if fl:
            io={n for n,b in enumerate(q['bcs']) if b['type'] in ('inlet','pinlet','outlet')}
            for _,s in gmsh.model.getBoundary([(3,int(v)) for v in fl],combined=True,oriented=False):
                if not on[abs(s)]&io: on[abs(s)].add(len(q['bcs']))
        isfl={g:bool(q['mats'][i].get('fl')) for i in range(len(parts)) for g in gmsh.model.getEntitiesForPhysicalGroup(3,i+1)}
        nif=0
        for s in surf:
            up=[int(v) for v in gmsh.model.getAdjacencies(2,s)[0]]
            if len(up)==2 and sorted(isfl.get(v,False) for v in up)==[False,True]: on[s].add(len(q['bcs'])+1); nif+=1
        if mag or is_em(q):
            for _,s in gmsh.model.getBoundary([(3,int(v)) for v in air+[g for t in parts for d,g in t]],combined=True,oriented=False):
                on[abs(s)].add(len(q['bcs'])+2)
        keys=sorted({tuple(sorted(v)) for v in on.values() if v})
        for k,key in enumerate(keys): gmsh.model.addPhysicalGroup(2,[s for s in surf if tuple(sorted(on[s]))==key],k+1)
        rest=[s for s in surf if not on[s]]
        if rest: gmsh.model.addPhysicalGroup(2,rest,len(keys)+1)
        areas=[sum(occ.getMass(2,s) for s in f)*1e-6 for f in faces]
        h=float(q['h'])
        for k,v in {'Mesh.MeshSizeMax':h,'Mesh.MeshSizeMin':h/20,'Mesh.MeshSizeFromCurvature':20,
            'Mesh.Algorithm3D':alg,'Mesh.ElementOrder':1 if mag or is_em(q) else 2,'Mesh.HighOrderOptimize':2,
            'Mesh.OptimizeNetgen':1,'Mesh.MshFileVersion':2.2}.items(): gmsh.option.setNumber(k,v)
        if mag:  # fine in the parts, coarse far away
            gmsh.option.setNumber('Mesh.MeshSizeMax',h*8); gmsh.option.setNumber('Mesh.MeshSizeFromCurvature',0)
            vol=[g for t in parts for d,g in t]
            gmsh.model.mesh.setSize(gmsh.model.getEntities(0),h*8)
            pts=gmsh.model.getBoundary([(3,int(v)) for v in vol],combined=False,oriented=False,recursive=True)
            gmsh.model.mesh.setSize(pts,h)
            fld=gmsh.model.mesh.field; fd=fld.add('Distance')
            fld.setNumbers(fd,'SurfacesList',[abs(s) for _,s in gmsh.model.getBoundary([(3,int(v)) for v in vol],combined=False,oriented=False)])
            fld.setNumber(fd,'Sampling',50)
            th=fld.add('Threshold'); 
            for k,v in {'InField':fd,'SizeMin':h,'SizeMax':h*8,'DistMin':h,'DistMax':pad}.items(): fld.setNumber(th,k,v)
            fld.setAsBackgroundMesh(th)
        gmsh.model.mesh.generate(3)
        extra={'nif':nif,'faces':[[int(s) for s in f] for f in faces],'vols':[[int(g) for g in gmsh.model.getEntitiesForPhysicalGroup(3,i+1)] for i in range(len(parts))]}
        if is_em(q):
            extra['ports']=[]
            for n,f in enumerate(faces):
                bx=np.array([gmsh.model.getBoundingBox(2,s) for s in f])
                up={int(v) for s in f for v in gmsh.model.getAdjacencies(2,s)[0]}
                own=[i for i,v in enumerate(extra['vols']) if up&set(v)]
                assert len(own)==1 and all(len(gmsh.model.getAdjacencies(2,s)[0])==1 for s in f),f'condition {n+1}: a wave condition must be on an outer face of one part'
                ids=np.concatenate([gmsh.model.mesh.getElementsByType(2,s)[1] for s in f])
                tri=np.array([gmsh.model.mesh.getNode(int(i))[0] for i in ids]).reshape(-1,3,3)
                extra['ports'].append({'box':bx[:,:3].min(0).tolist()+bx[:,3:].max(0).tolist(),'part':own[0],'tri':tri.tolist()})
        return keys,areas,extra
    for heal,alg in ((False,10),(False,1),(True,1)):
        try: keys,areas,extra=build(heal,alg); break
        except AssertionError: raise
        except Exception as e:
            log.append(f'gmsh retry: {e}')
            if heal: raise
    gmsh.write('p.msh')
    tags,xyz,_=gmsh.model.mesh.getNodes()
    pos=dict(zip(tags.tolist(),xyz.reshape(-1,3)))
    order=1 if is_mag(q) or is_em(q) else 2
    tet,trt,nv,nt=(4,2,4,3) if order==1 else (11,9,10,6)
    tri=gmsh.model.mesh.getElementsByType(trt)[1].reshape(-1,nt)[:,:3]
    ids,inv=np.unique(tri,return_inverse=True)
    V=np.array([pos[i] for i in ids.tolist()])
    ne=len(gmsh.model.mesh.getElementsByType(tet)[0])
    q10=gmsh.model.mesh.getElementQualities(gmsh.model.mesh.getElementsByType(tet)[0],'minSICN')
    M={'pos':pos,'nif':extra['nif'],'ports':extra.get('ports')}
    if order==2:
        get=lambda t,tags,n:np.concatenate([gmsh.model.mesh.getElementsByType(t,g)[1] for g in tags] or [[]]).astype(np.int64).reshape(-1,n)
        M['tets']=[get(11,v,10) for v in extra['vols']]; M['faces']=[get(9,f,6) for f in extra['faces']]
    gmsh.finalize()
    return V,inv.reshape(-1,3),{'ne':ne,'nn':len(tags),'qmin':float(min(q10))},keys,areas,M

def linsys(nn,abort=True):
    if nn<60000: return 'Linear System Solver = Direct\n Linear System Direct Method = Umfpack'
    return ('Linear System Solver = Iterative\n Linear System Iterative Method = BiCGStabl\n BiCGStabl polynomial degree = 4\n'
        ' Linear System Preconditioning = ILU1\n Linear System Max Iterations = 5000\n Linear System Convergence Tolerance = 1e-8\n Linear System Abort Not Converged = '+str(abort))

def flow_numbers(q,areas,st):
    # inlet speed, hydraulic size, Reynolds number and the wall-function layer (y+ about 50)
    fm=next(m for m in q['mats'] if m.get('fl')); ins=[n for n,b in enumerate(q['bcs']) if b['type']=='inlet']
    U=max(abs(q['bcs'][n]['v'][0]) for n in ins); D=(4*sum(areas[n] for n in ins)/np.pi)**0.5
    rho,mu=float(fm['rho']),float(fm.get('mu',0.001)); Re=rho*U*D/mu
    ut=U*(0.0395*max(Re,1.0)**-0.25)**0.5
    wd=float(q.get('wd') or 0)/1000 or min(50*mu/(rho*ut),0.1*D)
    st.update(re=Re,yplus=rho*ut*wd/mu)
    return U,D,wd

def pin_re(q,areas,W,st):
    # pressure inlet: the speed is a result, so Reynolds is computed after the solve
    ins=[n for n,b in enumerate(q['bcs']) if b['type']=='pinlet']
    if not ins: return
    fm=next(m for m in q['mats'] if m.get('fl')); D=(4*sum(areas[n] for n in ins)/np.pi)**0.5
    st['re']=float(fm['rho'])*float(np.linalg.norm(W,axis=1).max())*D/float(fm.get('mu',0.001))

def sif_ac(q,nn,keys):
    B=q['bcs']; assert {b['type'] for b in B}<={'psrc','imped'},'acoustics takes only sound source and impedance conditions'
    f=float(q.get('freq') or 0); assert f>0,'frequency must be positive'
    o=['Header\n Mesh DB "." "p"\nEnd',
       f'Simulation\n Coordinate System = Cartesian 3D\n Simulation Type = Steady\n Steady State Max Iterations = 1\n Angular Frequency = {2*np.pi*f}\n Post File = "case.vtu"\n Ascii Output = True\nEnd',
       'Equation 1\n Active Solvers(1) = 1\nEnd']
    for i,m in enumerate(q['mats']):
        o.append(f'Body {i+1}\n Target Bodies(1) = {i+1}\n Equation = 1\n Material = {i+1}\nEnd')
        o.append(f"Material {i+1}\n Density = {m['rho']}\n Sound Speed = {m['c']}\nEnd")
    big=nn>=60000
    o.append('Solver 1\n Equation = Helmholtz\n Procedure = "HelmholtzSolve" "HelmholtzSolver"\n Variable = "Acoustic[Acoustic Re:1 Acoustic Im:1]"\n Variable Dofs = 2\n '
        +('Linear System Solver = Iterative\n Linear System Iterative Method = BiCGStabl\n BiCGStabl polynomial degree = 4\n Linear System Preconditioning = ILU2\n Linear System Preconditioning Damp Coefficient Im = 1.0\n Linear System Max Iterations = 5000\n Linear System Convergence Tolerance = 1e-8\n Linear System Abort Not Converged = True' if big else linsys(nn))+'\nEnd')
    c=float(q['mats'][0]['c']); rho=float(q['mats'][0]['rho'])
    for k,key in enumerate(keys):
        L={}
        for n in key:
            if n>=len(B): continue
            t,v=B[n]['type'],B[n]['v']
            if t=='psrc': L['Acoustic Re']=v[0]; L['Acoustic Im']=0
            else: L['Wave Impedance 1']=(v[0]/rho) if v[0]>0 else c
        o.append(f'Boundary Condition {k+1}\n Target Boundaries(1) = {k+1}\n'+''.join(f' {a} = {x}\n' for a,x in L.items())+'End')
    return '\n'.join(o)+'\n'

MU0=4e-7*np.pi

def bh_table(m):
    # UI sends [[H,B],...] from (0,0); Elmer's "H-B Curve" wants rows "B H" (H as a function of |B|)
    P=m.get('bh')
    if not P: return None
    P=np.array(P,float); assert P.ndim==2 and P.shape[1]==2 and len(P)>=4 and not P[0].any(),'B-H curve: needs (0,0) and at least 3 points'
    d=np.diff(P,axis=0); assert (d>0).all() and (d[:,1]/d[:,0]>=MU0*0.999).all(),'B-H curve: H and B must rise, slope not below mu0'
    assert not float(m.get('Br',0) or 0),'a permanent magnet cannot also have a B-H curve'
    H,B=P[-1]   # beyond the table the iron is fully saturated: slope mu0
    return [(b,h) for h,b in P]+[(B+x,H+x/MU0) for x in (0.5,3.0,20.0)]

def mag_change(out):
    # last nonlinear relative change of the AV solver (None if Elmer printed none)
    r=re.findall(r'ComputeChange: NS \(ITER=\d+\) \(NRM,RELC\): \(\s*\S+\s+(\S+)\s*\) :: mgdynamics\s*$',out,re.M|re.I)
    return float(r[-1]) if r else None

def em_freq(q): return float(q.get('emf') or 0)

HARM_FIELDS=tuple((k,n,sc,nc) for k,n,sc,nc in (('Bre','magnetic flux density re',1000,3),('Bim','magnetic flux density im',1000,3),
    ('Jre','current density re',1e-6,3),('Jim','current density im',1e-6,3),('Q','joule heating',1,1),('T','temperature',1,1)))

def skin_warnings(q):
    # skin depth of every conducting part; first-order elements need about 2 across it
    w=2*np.pi*em_freq(q); h=float(q['h']); out=[]
    for i,m in enumerate(q['mats']):
        sig=float(m.get('sig',0) or 0)
        if sig<=0 or float(m.get('NI',0) or 0): continue
        P=m.get('bh'); mur=P[1][1]/P[1][0]/MU0 if P else float(m.get('mur',1) or 1)
        d=(2/(w*MU0*mur*sig))**0.5*1000
        if h>d/2*1.01: out.append(f'part {i+1}: skin depth {d:.3g} mm, element size should be at most {d/2:.3g} mm')
    return out

def sif_mag(q,keys,relax=1.0):
    heat=bool(q['bcs'])   # eddy-current losses -> temperature
    assert not heat or em_freq(q)>0,'thermal conditions with magnetics need an eddy-current analysis (electromagnetic frequency > 0)'
    if heat:
        types={b['type'] for b in q['bcs']}
        assert types<={'temp','conv','flux'},'with eddy currents only temperature, convection and heat flux conditions are supported'
        assert types&{'temp','conv'},'heat needs a temperature or convection face'
        assert int(q.get('steps',1))==1,'eddy-current heating is steady: set time steps to 1'
    mats=q['mats']; n=len(mats); coils=[i for i,m in enumerate(mats) if float(m.get('NI',0) or 0)]
    f=em_freq(q); assert f>=0,'electromagnetic frequency must not be negative'
    assert not f or coils,'a harmonic (eddy current) analysis needs a coil (ampere-turns)'
    assert not f or not any(float(m.get('Br',0) or 0) for m in mats),'a permanent magnet is a static source; set the electromagnetic frequency to 0'
    wl=f'\n Angular Frequency = {2*np.pi*f:.12g}' if f else ''
    o=['Header\n Mesh DB "." "p"\nEnd',
       'Simulation\n Coordinate System = Cartesian 3D\n Simulation Type = Steady\n Steady State Max Iterations = 1'+wl+'\n Post File = "case.vtu"\n Ascii Output = True\nEnd']
    S=[]
    if coils: S.append('Equation = CoilSolver\n Procedure = "CoilSolver" "CoilSolver"\n Linear System Solver = Iterative\n Linear System Iterative Method = BiCGStab\n Linear System Preconditioning = ILU2\n Linear System Max Iterations = 1000\n Linear System Convergence Tolerance = 1e-8\n Coil Closed = Logical True\n Narrow Interface = Logical True\n Calculate Elemental Fields = Logical True\n Fix Input Current Density = True')
    S.append('Equation = MGDynamics\n Procedure = "MagnetoDynamics" "WhitneyAVSolver"\n'+(' Fix Input Current Density = True\n jfix: Linear System Iterative Method = idrs\n jfix: Linear System Preconditioning = ILU1\n Use Elemental CoilCurrent = True\n' if coils else '')
        +' Linear System Solver = Iterative\n Linear System Iterative Method = BiCGStabl\n BiCGStabl Polynomial Degree = 6\n Linear System Preconditioning = none\n Linear System Max Iterations = 3000\n Linear System Convergence Tolerance = 1e-8\n Linear System Abort Not Converged = False')
    S.append('Equation = MGDynamicsCalc\n Procedure = "MagnetoDynamics" "MagnetoDynamicsCalcFields"\n Calculate Nodal Fields = True\n Calculate Elemental Fields = False\n Calculate Magnetic Flux Density = True\n Linear System Solver = Iterative\n Linear System Symmetric = True\n Linear System Iterative Method = CG\n Linear System Preconditioning = ILU0\n Linear System Max Iterations = 5000\n Linear System Convergence Tolerance = 1e-8')
    if f:
        i=next(i for i,x in enumerate(S) if 'WhitneyAVSolver' in x)
        S[i]=('Equation = MGDynamics\n Procedure = "MagnetoDynamics" "WhitneyAVHarmonicSolver"\n Variable = "AV[AV re:1 AV im:1]"'+wl
            +'\n Use Elemental CoilCurrent = Logical True\n Fix Input Current Density = False\n Linear System Symmetric = True\n Linear System Solver = Iterative\n Linear System Iterative Method = BiCGStabl\n BiCGStabl Polynomial Degree = 6\n Linear System Preconditioning = none\n Linear System Max Iterations = 8000\n Linear System Convergence Tolerance = 1e-7\n Linear System Abort Not Converged = True')
        i=next(i for i,x in enumerate(S) if 'MagnetoDynamicsCalcFields' in x)
        S[i]+=wl+'\n Calculate Current Density = True\n Calculate Joule Heating = True'
    bh=[bh_table(m) for m in mats]
    if any(bh):
        # saturation: Newton iterations on the AV solver (damped Picard on the retry)
        i=next(i for i,x in enumerate(S) if 'WhitneyAVSolver' in x)
        S[i]+=(f'\n Nonlinear System Max Iterations = {40 if relax==1 else 150}\n Nonlinear System Convergence Tolerance = 1e-5\n Nonlinear System Relaxation Factor = {relax}'
            +('\n Newton-Raphson Iteration = Logical True' if relax==1 else ''))
    nem=len(S)
    if heat:
        i=next(i for i,x in enumerate(S) if 'MagnetoDynamicsCalcFields' in x)
        S[i]=S[i].replace('Calculate Elemental Fields = False','Calculate Elemental Fields = True')
        S.append('Equation = Heat Equation\n Procedure = "HeatSolve" "HeatSolver"\n Variable = Temperature\n Linear System Solver = Iterative\n Linear System Iterative Method = BiCGStab\n Linear System Preconditioning = ILU1\n Linear System Max Iterations = 5000\n Linear System Convergence Tolerance = 1e-9\n Linear System Abort Not Converged = True')
    ids=list(range(1,nem+1))
    o+= [f'Solver {i+1}\n {s}\nEnd' for i,s in enumerate(S)]
    o.append(f'Equation 1\n Active Solvers({len(ids)-(1 if coils else 0)}) = {" ".join(map(str,ids[1 if coils else 0:]))}\nEnd')
    if coils: o.append(f'Equation 2\n Active Solvers({len(ids)}) = {" ".join(map(str,ids))}\nEnd')
    if heat:
        for e,a in ((3,ids[1 if coils else 0:]),(4,ids)):
            o.append(f'Equation {e}\n Active Solvers({len(a)+1}) = {" ".join(map(str,a+[nem+1]))}\nEnd')
        o.append('Body Force 1\n Joule Heat = Logical True\nEnd')
    AX=((1,0,0),(0,1,0),(0,0,1))
    for i in range(n+1):
        coil=i in coils
        o.append(f'Body {i+1}\n Target Bodies(1) = {i+1}\n Equation = {(2 if coil else 1)+(2 if heat and i<n else 0)}\n Material = {i+1}\n'+(' Body Force = 1\n' if heat and i<n and not coil else '')+'End')
        m=mats[i] if i<n else {}
        M=f"Material {i+1}\n Relative Permeability = {float(m.get('mur',1) or 1)}\n Relative Permittivity = 1\n"
        if coil: M+=' Electric Conductivity = 1\n'
        elif f and i<n and float(m.get('sig',0) or 0)>0: M+=f" Electric Conductivity = {float(m['sig'])}\n"
        if i<n and bh[i]:
            M+=' H-B Curve = Variable "dummy"\n  Real Cubic Monotone\n'+''.join(f'   {b:.9g} {h:.9g}\n' for b,h in bh[i])+'  End\n'
        if heat and i<n: M+=f" Density = {m['rho']}\n Heat Conductivity = {m['k']}\n Heat Capacity = {m.get('cp',460)}\n"
        br=float(m.get('Br',0) or 0)
        if br:
            d=int(m.get('mdir',4)); mag=br/(4e-7*np.pi)/float(m.get('mur',1) or 1)*(-1 if d%2 else 1)
            for a in range(3): M+=f' Magnetization {a+1} = Real {mag if a==d//2 else 0}\n'
        o.append(M+'End')
    for k,i in enumerate(coils):
        a=AX[int(mats[i].get('cax',2))]
        o.append(f'Component {k+1}\n Name = String "Coil{k+1}"\n Coil Type = String "test"\n Master Bodies(1) = Integer {i+1}\n Desired Coil Current = Real {float(mats[i]["NI"])}\n Coil Normal(3) = {a[0]} {a[1]} {a[2]}\nEnd')
    for k,key in enumerate(keys):
        far=len(q['bcs'])+2 in key
        th=''
        for j in key:
            if j>=len(q['bcs']): continue
            t,v=q['bcs'][j]['type'],q['bcs'][j]['v']
            if t=='temp': th+=f' Temperature = {v[0]}\n'
            elif t=='flux': th+=f' Heat Flux = {v[0]}\n'
            else: th+=f' Heat Transfer Coefficient = {v[0]}\n External Temperature = {v[1]}\n'
        o.append(f'Boundary Condition {k+1}\n Target Boundaries(1) = {k+1}\n'+th+((' AV re {e} = 0\n AV re = 0\n AV im {e} = 0\n AV im = 0\n' if f else ' AV {e} = 0\n AV = 0\n jfix = Real 0\n') if far else '')+'End')
    return '\n'.join(o)+'\n'

EM_TYPES=('eport','eplane','eabs')
def is_em(q): return any(b['type'] in EM_TYPES for b in q['bcs'])
EM_FIELDS=(('Ere','electric field re',1,3),('Eim','electric field im',1,3))

def em_need_h(q):
    # 12 first-order elements per wavelength, in mm
    f=em_freq(q); assert f>0,'electromagnetic waves need a positive electromagnetic frequency'
    n=max((float(m.get('epsr',1) or 1)*float(m.get('mur',1) or 1))**0.5 for m in q['mats'])
    return 299792458.0/(f*n)*1000/12

def te10(box,n):
    # axis-aligned rectangular port: a = long side (sine profile), E along the short side
    d=[box[i+3]-box[i] for i in range(3)]; z=min(range(3),key=lambda i:d[i])
    u=[i for i in range(3) if i!=z]; a=max(u,key=lambda i:d[i]); b=next(i for i in u if i!=a)
    assert d[z]<=1e-3*d[b]+1e-4,f'condition {n+1}: a TE10 port must be a flat rectangle normal to X, Y or Z'
    return a,b,box[a]/1000,d[a]/1000

def sif_em(q,nn,keys,ports):
    B=q['bcs']; mats=q['mats']; f=em_freq(q); em_need_h(q); w=2*np.pi*f; k0=w/299792458.0
    assert {b['type'] for b in B}<=set(EM_TYPES),'wave analysis takes only the three wave conditions'
    assert {'eport','eplane'}&{b['type'] for b in B},'wave analysis needs a source face'
    for i,m in enumerate(mats):
        assert not m.get('NI') and not m.get('Br'),'remove coils and magnets from a wave analysis'
        assert float(m.get('sig',0) or 0)<1e4,f'part {i+1} is a metal: set its conductivity to 0 if it is a dielectric; for a metal object cut it out of the field region (faces without a condition are metal walls)'
    o=['Header\n Mesh DB "." "p"\nEnd',
       f'Simulation\n Coordinate System = Cartesian 3D\n Simulation Type = Steady\n Steady State Max Iterations = 1\n Angular Frequency = {w:.12g}\n Post File = "case.vtu"\n Ascii Output = True\nEnd',
       'Equation 1\n Active Solvers(2) = 1 2\nEnd']
    for i,m in enumerate(mats):
        er=float(m.get('epsr',1) or 1); td=float(m.get('tand',0) or 0)
        o.append(f'Body {i+1}\n Target Bodies(1) = {i+1}\n Equation = 1\n Material = {i+1}\nEnd')
        o.append(f"Material {i+1}\n Relative Permittivity = {er}\n Relative Permittivity im = {er*td}\n Relative Reluctivity = {1/float(m.get('mur',1) or 1)}\n Electric Conductivity = {float(m.get('sig',0) or 0)}\nEnd")
    lin=('Linear System Solver = Direct\n Linear System Direct Method = Umfpack' if nn<60000 else
        'Linear System Solver = Iterative\n Linear System Iterative Method = BiCGStabl\n BiCGStabl polynomial degree = 4\n Linear System Preconditioning = ILU1\n Linear System Max Iterations = 8000\n Linear System Convergence Tolerance = 1e-7\n Linear System Abort Not Converged = True')
    o.append(f'Solver 1\n Equation = VectorHelmholtz\n Procedure = "VectorHelmholtz" "VectorHelmholtzSolver"\n Variable = "E[E re:1 E im:1]"\n Angular Frequency = {w:.12g}\n '+lin+'\nEnd')
    o.append(f'Solver 2\n Equation = WaveFields\n Procedure = "VectorHelmholtz" "VectorHelmholtzCalcFields"\n Field Variable = String "E"\n Angular Frequency = {w:.12g}\n Calculate Electric Field = True\n Calculate Nodal Fields = True\n Calculate Elemental Fields = False\n Linear System Solver = Iterative\n Linear System Iterative Method = CG\n Linear System Preconditioning = ILU0\n Linear System Max Iterations = 5000\n Linear System Convergence Tolerance = 1e-8\nEnd')
    for k,key in enumerate(keys):
        own=[n for n in key if n<len(B)]; assert len(own)<2,'two wave conditions share a face'
        s=''
        if own:
            n=own[0]; t,v=B[n]['type'],B[n]['v']; P=ports[n]; m=mats[P['part']]
            kk=k0*(float(m.get('epsr',1) or 1)*float(m.get('mur',1) or 1))**0.5
            mode=t=='eport' or (t=='eabs' and int(v[0])==1)
            if mode:
                a,b,a0,la=te10(P['box'],n); kc=np.pi/la
                assert kk>kc,f'condition {n+1}: below the TE10 cut-off; use a frequency above {f*kc/kk/1e9:.4g} GHz'
                beta=(kk**2-kc**2)**0.5
            else: beta=kk
            s=f' Electric Robin Coefficient im = Real {beta:.12g}\n'
            if t=='eport': s+=f' Magnetic Boundary Load {b+1} = Variable "Coordinate {a+1}"\n  Real MATC "{-2*beta*v[0]:.12g}*sin({kc:.12g}*(tx-({a0:.12g})))"\n'
            if t=='eplane':
                for c in range(3): s+=f' Magnetic Boundary Load {c+1} = Real {-2*beta*v[c]:.12g}\n'
        elif len(B)+2 in key: s=' E re {e} = 0\n E im {e} = 0\n'
        o.append(f'Boundary Condition {k+1}\n Target Boundaries(1) = {k+1}\n'+s+'End')
    return '\n'.join(o)+'\n'

def sparams(q,ports,P,E):
    # P: result nodes (mm), E: complex nodal field. Port 1 = source face, ports 2.. = absorbing faces in list order
    B=q['bcs']; src=[n for n,b in enumerate(B) if b['type'] in ('eport','eplane')]
    if len(src)!=1: return None,None
    k0=2*np.pi*em_freq(q)/299792458.0; tree=cKDTree(P); s=src[0]
    def project(n):
        t,v=B[n]['type'],B[n]['v']; Pt=ports[n]; m=q['mats'][Pt['part']]
        mur=float(m.get('mur',1) or 1); kk=k0*(float(m.get('epsr',1) or 1)*mur)**0.5
        tri=np.array(Pt['tri'],float); Ev=E[tree.query(tri)[1]]
        L=np.array([[.5,.5,0],[0,.5,.5],[.5,0,.5]])
        X=np.einsum('qc,ncd->nqd',L,tri); F=np.einsum('qc,ncd->nqd',L,Ev)
        A=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
        W=np.repeat(A[:,None]/3,3,axis=1)
        if t=='eport' or (t=='eabs' and int(v[0])==1):
            a,b,a0,la=te10(Pt['box'],n); beta=(kk**2-(np.pi/la)**2)**0.5
            phi=np.einsum('qc,nc->nq',L,np.sin(np.pi*(tri[...,a]/1000-a0)/la)); comp=F[...,b]   # same interpolation as E
        else:
            e=np.array(B[s]['v'],float) if B[s]['type']=='eplane' else np.eye(3)[te10(ports[s]['box'],s)[1]]
            beta=kk; phi=np.ones(X.shape[:2]); comp=F@(e/np.linalg.norm(e))
        amp=(W*phi*comp).sum()/(W*phi**2).sum()
        return amp,beta/mur*(W*phi**2).sum()   # second value: power per |amp|^2
    a1,p1=project(s); E0=float(np.linalg.norm(B[s]['v']))
    assert E0>0,'the source amplitude is zero'
    # Elmer's load enters the port condition without i, so the incident wave is +-i*E0; a passive port picks the sign
    inc=1j*E0 if (a1/1j).real>=0 else -1j*E0
    S=[a1/inc-1]
    for n,b in enumerate(B):
        if b['type']=='eabs': a,p=project(n); S.append(a/inc*(p/p1)**0.5)
    db=lambda x:20*np.log10(max(abs(x),1e-6))
    text=' · '.join(f'S{i+1}1 = {abs(x):.3f} ({db(x):.1f} dB, {np.degrees(np.angle(x)):.0f}°)' for i,x in enumerate(S))
    return text,float(sum(abs(x)**2 for x in S))

def sif(q,nn,keys,areas,st_out=None,nif=0,ports=None):
    st_out={} if st_out is None else st_out
    if is_em(q): return sif_em(q,nn,keys,ports)
    if is_mag(q): return sif_mag(q,keys)
    if is_ac(q): return sif_ac(q,nn,keys)
    B=q['bcs']; types={b['type'] for b in B}; fl=[bool(m.get('fl')) for m in q['mats']]
    assert 'imped' not in types,'impedance needs a sound source'
    turb=bool(q.get('turb')); two=bool(q.get('fsi2'))
    flow=any(fl); pin='pinlet' in types
    if flow: assert types&{'inlet','pinlet'} and 'outlet' in types,'flow needs an inlet (speed or pressure) and an outlet face'
    else: assert not types&{'inlet','pinlet','outlet'},'inlet/outlet need a fluid part'
    assert not (pin and 'inlet' in types),'use either a speed inlet or a pressure inlet, not both'
    assert not (pin and turb),'pressure inlet is laminar only: switch the turbulence model off'
    cur=bool(types&{'volt','amp'}); heat=cur or bool(types&{'temp','flux','conv'}); st=bool(types&{'fix','force','press'})
    assert not st or not all(fl),'structural loads need a solid part'
    assert heat or st or flow,'no boundary condition'
    assert not st or 'fix' in types,'structural loads need a fixed face'
    assert not heat or types&{'temp','conv'},'heat needs a temperature or convection face'
    assert not cur or 'volt' in types,'current needs a voltage face'
    assert not turb or flow,'turbulence needs a fluid part with inlet and outlet'
    assert not two or (flow and st),'two-way FSI needs fluid flow and structural conditions on a solid'
    assert not two or nif,'two-way FSI: the fluid and solid parts do not touch'
    if flow and not pin:
        U,D,wd=flow_numbers(q,areas,st_out)
        k0=1.5*(0.05*U)**2; om0=k0**0.5/(0.09**0.25*0.07*D)
    n_t=int(q.get('steps',1)); assert 1<=n_t<=40,'steps must be 1..40'
    assert n_t==1 or q['dur']>0,'duration must be positive'
    def lin(sym):
        if nn<60000: return 'Linear System Solver = Direct\n Linear System Direct Method = Umfpack'
        return ('Linear System Solver = Iterative\n Linear System Iterative Method = BiCGStabl\n BiCGStabl polynomial degree = 4\n'
            ' Linear System Preconditioning = ILU1\n Linear System Max Iterations = 5000\n Linear System Convergence Tolerance = 1e-8\n Linear System Abort Not Converged = True')
    S=[]
    coupled=turb or two; cv='\n Steady State Convergence Tolerance = 1e-4' if coupled else ''
    if turb: S.append('Equation = Distance\n Procedure = "DistanceSolve" "DistanceSolver1"\n Variable = "Wall Distance"\n Exec Solver = Before All')
    if flow: S.append('Equation = Navier-Stokes\n Procedure = "FlowSolve" "FlowSolver"\n Variable = Flow Solution[Velocity:3 Pressure:1]\n Stabilize = True\n Nonlinear System Convergence Tolerance = 1e-5\n '
        +('Nonlinear System Max Iterations = 1\n Nonlinear System Relaxation Factor = 0.5\n ' if turb else 'Nonlinear System Max Iterations = 60\n Nonlinear System Newton After Iterations = 5\n Nonlinear System Relaxation Factor = 0.7\n ')+lin(0)+cv)
    if turb: S.append('Equation = SST K-Omega\n Procedure = "SSTKomega" "SSTKomega"\n Variable = "ko[Kinetic Energy:1 Kinetic Dissipation:1]"\n Nonlinear System Max Iterations = 5\n Nonlinear System Convergence Tolerance = 1e-3\n Nonlinear System Relaxation Factor = 0.75\n Steady State Relaxation Factor = 0.75\n '
        +'Linear System Solver = Iterative\n Linear System Iterative Method = BiCGStabl\n Linear System Preconditioning = ILU1\n Linear System Max Iterations = 1000\n Linear System Convergence Tolerance = 1e-7'+cv)
    if cur: S.append('Equation = Current\n Procedure = "StatCurrentSolve" "StatCurrentSolver"\n Variable = Potential\n Calculate Joule Heating = True\n '+lin(1))
    if heat: S.append('Equation = Heat Equation\n Procedure = "HeatSolve" "HeatSolver"\n Variable = Temperature\n '+lin(0))
    if st: S.append('Equation = Linear elasticity\n Procedure = "StressSolve" "StressSolver"\n Variable = -dofs 3 Displacement\n Calculate Stresses = True\n '+lin(1)+(cv+'\n Nonlinear System Relaxation Factor = 0.5' if two else cv))
    if two: S.append('Equation = Mesh Update\n Procedure = "MeshSolve" "MeshSolver"\n '+('Compute Mesh Velocity = True\n ' if n_t>1 else '')+linsys(nn)+cv)
    o=['Header\n Mesh DB "." "p"\nEnd','Simulation\n Coordinate System = Cartesian 3D\n '+('Simulation Type = Transient\n Timestepping Method = BDF\n BDF Order = 1\n Timestep Intervals = '+str(n_t)+'\n Timestep Sizes = '+str(q['dur']/n_t)+'\n Output Intervals = 1' if n_t>1 else 'Simulation Type = Steady')+f'\n Steady State Max Iterations = {200 if turb else 40 if two else 1}\n Steady State Min Iterations = {2 if coupled else 1}\n Post File = "case.vtu"\n Ascii Output = True\nEnd',
       ]
    # Elmer needs equations numbered 1..N without gaps (a fluid-only model has just Equation 1)
    eq={k:e for e,k in enumerate(sorted(set(fl)),1)}
    for isfl,e in eq.items():
        FLU=('Navier','Heat Equation','Distance','SST K-Omega','Mesh Update')
        a=[str(i+1) for i,s in enumerate(S) if (any(x in s for x in FLU) if isfl else not any(x in s for x in FLU if x!='Heat Equation'))]
        assert a,'a solid part has no physics; select only the fluid part'
        o.append(f'Equation {e}\n Active Solvers({len(a)}) = {" ".join(a)}\n'+(' Convection = Computed\n' if isfl else '')+'End')
    if cur: o.append('Body Force 1\n Joule Heat = Logical True\nEnd')
    for i,m in enumerate(q['mats']):
        o.append(f'Body {i+1}\n Target Bodies(1) = {i+1}\n Equation = {eq[fl[i]]}\n Material = {i+1}\n'+(' Body Force = 1\n' if cur and not fl[i] else '')+'End')
        M=f"Material {i+1}\n Density = {m['rho']}\n Heat Conductivity = {m['k']}\n Electric Conductivity = {m['sig']}\n Youngs Modulus = {m['E']*1e6}\n Poisson Ratio = {m['nu']}\n"
        M+=f" Viscosity = {m.get('mu',0.001)}\n Heat Capacity = {m.get('cp',460)}\n"
        if turb and fl[i]: M+=' Viscosity Model = sst k-omega\n'
        if heat: M+=f" Heat Expansion Coefficient = {m['alpha']}\n Reference Temperature = {q['Tref']}\n"
        o.append(M+'End')
    if n_t>1 or turb:
        o.append(f'Initial Condition 1\n Temperature = {q["Tref"]}\n Velocity 1 = 0\n Velocity 2 = 0\n Velocity 3 = 0\n Pressure = 0\n'+(f' Kinetic Energy = {k0}\n Kinetic Dissipation = {om0}\n' if turb else '')+'End')
        o=[x.replace('\n Equation = ','\n Initial Condition = 1\n Equation = ') if x.startswith('Body ') and not x.startswith('Body Force') else x for x in o]
    o+= [f'Solver {i+1}\n {s}\nEnd' for i,s in enumerate(S)]
    for k,key in enumerate(keys):
        L={}
        for n in key:
            if n==len(B):
                if st and not all(fl): L['FSI BC']='True'
                opening={B[m]['type'] for m in key if m<len(B)}&{'inlet','pinlet','outlet'}
                if turb and not opening:
                    L.update({'Normal-Tangential Velocity':'True','Velocity 1':0,'Wall Law':'True','Boundary Layer Thickness':wd,'Surface Roughness':0,'Wall Distance':wd})
                else:
                    for a in range(3): L[f'Velocity {a+1}']=0
                if two:
                    onif=len(B)+1 in key
                    for a in range(3): L[f'Mesh Update {a+1}']=f'Equals Displacement {a+1}' if onif else 0
                    if onif and n_t>1 and not turb:
                        for a in range(3): L[f'Velocity {a+1}']=f'Equals Mesh Velocity {a+1}'
                continue
            if n>len(B): continue
            t,v=B[n]['type'],B[n]['v']
            add=lambda name,x:L.__setitem__(name,L.get(name,0)+x)
            if t=='temp': L['Temperature']=v[0]
            elif t=='flux': add('Heat Flux',v[0])
            elif t=='conv': L['Heat Transfer Coefficient']=v[0]; L['External Temperature']=v[1]
            elif t=='inlet':
                L['Normal-Tangential Velocity']='True'; L['Velocity 1']=-v[0]; L['Velocity 2']=0; L['Velocity 3']=0
                if turb: L['Kinetic Energy']=k0; L['Kinetic Dissipation']=om0
            elif t in ('pinlet','outlet'):
                # with a pressure inlet both ends fix the pressure unknown itself (no traction sign convention involved)
                L['Normal-Tangential Velocity']='True'; L['Velocity 2']=0; L['Velocity 3']=0; L['Pressure' if pin else 'External Pressure']=v[0]
            elif t=='volt': L['Potential']=v[0]
            elif t=='amp': add('Current Density',v[0])
            elif t=='press': add('Normal Force',-v[0]*1e6)
            elif t=='force':
                for a in range(3): add(f'Force {a+1}',v[a]/areas[n])
            elif t=='fix':
                for a in range(3): L[f'Displacement {a+1}']=0
        o.append(f'Boundary Condition {k+1}\n Target Boundaries(1) = {k+1}\n'+''.join(f' {a} = {x}\n' for a,x in L.items())+'End')
    return '\n'.join(o)+'\n'

FIELDS=(('B','magnetic flux density',1000,3),('Ar','acoustic re',1,1),('Ai','acoustic im',1,1),('K','kinetic energy',1,1),('T','temperature',1,1),('P','potential',1,1),('U','displacement',1000,3),('S','vonmises',1e-6,1),('W','velocity',1,3),('Pa','pressure',1,1))

def read_vtu(fn,fields=FIELDS):
    # Elmer VTU, ascii or appended raw binary (its default for "Post File").
    # Only the fields we use are read, each checked against the node count:
    # an unused array of the wrong length (Elmer wrote stress_xz with 3x values) must not fail the job.
    data=open(fn,'rb').read(); raw=None
    i=data.find(b'<AppendedData')
    if i>=0:
        j=data.index(b'>',i); assert b'encoding="raw"' in data[i:j],f'{fn}: unknown appended encoding'
        raw=data[data.index(b'_',j)+1:]; data=data[:i]+b'</VTKFile>'
    root=ET.fromstring(data)
    order='>' if root.get('byte_order')=='BigEndian' else '<'
    TYPES={'Float32':'f4','Float64':'f8','Int32':'i4','Int64':'i8','UInt32':'u4','UInt64':'u8','UInt8':'u1','Int8':'i1'}
    htype=np.dtype(order+TYPES[root.get('header_type','UInt32')])
    assert not root.get('compressor'),f'{fn}: compressed result file'
    pieces=root.findall('.//Piece'); assert len(pieces)==1,f'{fn}: expected one piece, got {len(pieces)}'
    pc=pieces[0]; nn=int(pc.get('NumberOfPoints'))
    def arr(a,dtype=float):
        fmt=a.get('format','ascii')
        if fmt=='ascii': return np.array((a.text or '').split(),dtype=dtype)
        assert fmt=='appended' and raw is not None,f'{fn}: unsupported data format {fmt}'
        o=int(a.get('offset')); n=int(np.frombuffer(raw,htype,1,o)[0])
        t=np.dtype(order+TYPES[a.get('type')])
        assert n%t.itemsize==0 and o+htype.itemsize+n<=len(raw),f'{fn}: array {a.get("Name")} is truncated'
        return np.frombuffer(raw,t,n//t.itemsize,o+htype.itemsize).astype(dtype)
    P=arr(pc.find('Points/DataArray')); assert P.size==3*nn,f'{fn}: points {P.size}, nodes {nn}'
    cells={a.get('Name'):a for a in pc.findall('Cells/DataArray')}
    con,off,typ=(arr(cells[k],int) for k in ('connectivity','offsets','types'))
    start=np.concatenate(([0],off[:-1]))[np.isin(typ,(10,24))]; assert len(start),f'{fn}: no tetrahedra'
    f={}; bad=[]; found={}
    for a in pc.findall('PointData/DataArray'): found.setdefault((a.get('Name') or '').lower(),a)
    for key,name,_,nc in fields:
        k=name if name in found else next((k for k in found if name in k and not k.startswith(('mesh ','coil '))),None)
        if k is None: continue
        x=arr(found[k]); c=int(found[k].get('NumberOfComponents',1))
        if c<nc or x.size!=c*nn: bad.append(f'{k}: {x.size} values, {c} components'); continue
        f[k]=x.reshape(nn,c) if nc>1 else x.reshape(nn,c)[:,0]
    assert not bad,f'{fn}: broken result arrays for {nn} nodes: '+'; '.join(bad)
    return P.reshape(nn,3),con[start[:,None]+np.arange(4)],f

DEADLINE=None   # wall-clock limit of the running self test

def run(cmd):
    # one BLAS thread: for matrices of this size thread switching usually costs more than it gains
    r=subprocess.run(cmd,capture_output=True,text=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='1'),
                     timeout=None if DEADLINE is None else max(30,DEADLINE-time.time())); out=r.stdout+r.stderr; log.append(out[-3000:])
    assert r.returncode==0,cmd[0]+' failed'
    return out

def unconverged(out,tol):
    # last steady-state relative change of every solver (Elmer exits 0 even when it did not converge)
    last={}
    for m in re.finditer(r'ComputeChange: SS \(ITER=\d+\) \(NRM,RELC\): \(\s*\S+\s+(\S+)\s*\) :: (.+)',out):
        last[m.group(2).strip()]=float(m.group(1))
    return [f'{k}: {v:.1e}' for k,v in last.items() if v>tol]

def ccx_case(name,inp):
    open(name+'.inp','w').write(inp)
    log_=run(['ccx','-i',name])
    assert '*ERROR' not in log_,'CalculiX error: '+log_[log_.index('*ERROR'):][:600]
    return open(name+'.frd').read()

def solve_modal(q,M,out):
    # static (or thermal) step(s), then natural frequencies about that state in the same run
    n=int(q['modes']); assert 1<=n<=20,'number of frequencies must be 1..20'
    assert {b['type'] for b in q['bcs']}&{'fix','force','press','disp'},'frequency analysis needs a structural condition'
    step=f'*STEP, PERTURBATION\n*FREQUENCY\n{n}\n*NODE FILE\nU\n*END STEP\n'
    static=None
    try: frd=ccx_case('modal',ccx_inp(q,M)+step)
    except AssertionError:
        if not (q.get('contact') and float(q.get('mu_c') or 0)): raise
        static=ccx_case('case',ccx_inp(q,M))   # static results keep the friction
        frd=ccx_case('modal',ccx_inp(dict(q,mu_c=0),M)+step)
        out['warn'].append('the frequency step failed with friction: frequencies were computed with a frictionless loading; static results include friction')
    hz=eigen_hz(open('modal.dat').read())
    i=frd.find('1PMODE')
    shapes=read_frd(frd if i<0 else frd[i:]).get('DISP',[])
    assert hz and len(shapes)>=len(hz),'CalculiX gave no frequencies'
    if static is None: static=frd[:i] if i>=0 else ccx_case('case',ccx_inp(q,M))
    out['stats']['modes']=hz
    if any(x<=0 for x in hz): out['warn'].append('a frequency is zero or imaginary: a free rigid motion, or the loaded state is unstable')
    if q.get('contact'): out['warn'].append('frequencies with contact are linearised: contact stays as it was at the end of loading')
    return static,shapes[-len(hz):]

def add_modes(frames,shapes,used):
    for i,blk in enumerate(shapes):
        v=np.array([blk[k][:3] for k in used]); v/=max(np.linalg.norm(v,axis=1).max(),1e-30)
        a=np.linalg.norm(v,axis=1).round(4).tolist()
        for f in frames: f[f'M{i+1}']=a
        frames[0][f'D{i+1}']=v.round(4).ravel().tolist()   # direction, for the animation

def solve_dyn(q,M,out,used):
    # preload, then release the external loads: nonlinear free vibration, contact opens and closes
    T=float(q['dyn_t']); assert 0<T<=100,'vibration time must be between 0 and 100 s'
    types={b['type'] for b in q['bcs']}
    assert types&{'force','press'},'transient vibration needs a force or pressure to release'
    assert not types&{'temp','flux','conv'} and int(q.get('steps',1))==1,'transient vibration is mechanical only: no thermal conditions, 1 step'
    inp=ccx_inp(q,M); t0=inp.count('*STEP'); large='NLGEOM' in inp
    # implicit dynamics switches energy calculation on; CalculiX wants it requested already in the first step
    inp=inp.replace('*EL FILE\nS\n','*EL FILE\nS,ENER\n',1)
    # time step from the structure itself: 20 increments per period of the higher of the first two modes
    ccx_case('pilot',inp+'*STEP, PERTURBATION\n*FREQUENCY\n2\n*END STEP\n')
    fref=max(eigen_hz(open('pilot.dat').read()),default=0)
    dt=min(T/100,1/(20*fref)) if fref>0 else T/100
    if T/dt>2000: dt=T/2000; out['warn'].append(f'vibration time is long: limited to 2000 increments, motion near {fref:.4g} Hz is coarse; shorten the time')
    springs=re.findall(r'ELSET=(G\d+_\d)\n\*SPRING|TYPE=SPRING1, ELSET=(G\d+_\d)',inp)
    springs=sorted({a or b for a,b in springs})
    if springs: out['warn'].append('a free part: extra numerical damping (ALPHA=-0.3) is used so impacts converge; fast oscillations die out sooner than in reality')
    inp+='\n'.join(['*STEP, '+('NLGEOM, ' if large else '')+'INC=100000','*DYNAMIC'+(', ALPHA=-0.3' if springs else ''),f'{dt:.9g},{T:.9g},{T*1e-7:.9g},{dt:.9g}',]+
        # the soft springs only stabilise the static solution: take them out so free parts move freely
        (['*MODEL CHANGE, TYPE=ELEMENT, REMOVE']+springs if springs else [])+[
        '*CLOAD, OP=NEW','*DLOAD, OP=NEW','*NODE FILE','U','*EL FILE','S']+(['*CONTACT FILE','CDIS,CSTR'] if q.get('contact') else [])+['*END STEP'])+'\n'
    frd=ccx_case('dyn',inp); res=read_frd(frd)
    when={}; t=0.0   # time of every block, per field: CalculiX writes no CONTACT block while everything is apart
    for ln in frd.splitlines():
        if ln.startswith('  100C'): t=float(ln[12:24])
        elif ln.startswith(' -4'): when.setdefault(ln.split()[1],[]).append(t)
    times=when.get('DISP',[]); contact=dict(zip(when.get('CONTACT',[]),res.get('CONTACT',[])))
    start=max(i for i,t in enumerate(times) if t<=t0+1e-9)
    idx=list(range(start,len(times))); assert len(idx)>2,'CalculiX gave no vibration history'
    ts=np.array([times[i]-t0 for i in idx]); ts[0]=0
    U=np.array([[res['DISP'][i][n][:3] for n in used] for i in idx])
    # dominant frequency of the most strongly vibrating node and direction (resolution 1/T)
    j=int(U.std(0).argmax()); x=U.reshape(len(idx),-1)[:,j]
    g=np.linspace(0,ts[-1],1024); y=np.interp(g,ts,x); amp=np.abs(np.fft.rfft((y-y.mean())*np.hanning(1024),8192))
    k=int(amp[1:].argmax())+1
    out['stats']['fdom']=float(f'{k/(8192*g[1]):.4g}')
    frames=[]
    for m in np.unique(np.linspace(0,len(idx)-1,min(len(idx),int(min(max(60,8*fref*T),200)))).round().astype(int)):
        i=idx[m]; f={'U':np.linalg.norm(U[m],axis=1).round(5).tolist(),'W':U[m].round(5).ravel().tolist()}
        S=res['STRESS'][i]
        f['S']=[float(f'{np.sqrt(0.5*((v[0]-v[1])**2+(v[1]-v[2])**2+(v[2]-v[0])**2)+3*(v[3]**2+v[4]**2+v[5]**2)):.5g}') for v in (S[n] for n in used)]
        if q.get('contact'):
            C=contact.get(times[i],{})
            f['CP']=[float(f'{max(C[n][3],0):.5g}') if n in C and len(C[n])>3 else 0 for n in used]
        frames.append(f)
        out.setdefault('_t',[]).append(float(f'{ts[m]:.6g}'))
    return frames,out.pop('_t')

def eigen_hz(txt):
    if 'E I G E N V A L U E   O U T P U T' not in txt: return []
    t=txt.split('E I G E N V A L U E   O U T P U T',1)[1].split('P A R T I C I P A T I O N')[0]
    # symmetric solver: eigenvalue, rad/time, Hz, imaginary; unsymmetric (friction): rad/time, Hz, imaginary
    rows=[ln.split()[1:] for ln in t.splitlines() if re.match(r'\s*\d+\s+-?\d',ln)]
    return [float(f'{float(r[-2]):.6g}') if float(r[0])>0 else 0.0 for r in rows if len(r) in (3,4)]

# ---- CalculiX on the Gmsh mesh (units mm, N, s, K) ----
def tri6(X):
    # quadrature over a 6-node triangle: shape functions, area normal (length = weight*area)
    a,b,wa=0.445948490915965,0.108103018168070,0.223381589678011
    c,d,wc=0.091576213509771,0.816847572980459,0.109951743655322
    for L,w in [((a,a,b),wa),((a,b,a),wa),((b,a,a),wa),((c,c,d),wc),((c,d,c),wc),((d,c,c),wc)]:
        l1,l2,l3=L
        N=np.array([l1*(2*l1-1),l2*(2*l2-1),l3*(2*l3-1),4*l1*l2,4*l2*l3,4*l3*l1])
        d1=np.array([4*l1-1,0,-(4*l3-1),4*l2,-4*l2,4*(l3-l1)])   # d/dl1 with l3=1-l1-l2
        d2=np.array([0,4*l2-1,-(4*l3-1),4*l1,4*(l3-l2),-4*l1])
        yield N,0.5*w*np.cross(d1@X,d2@X)

C3D10=[0,1,2,3,4,5,6,7,9,8]   # gmsh 10-node tet -> CalculiX order
CFACES=((0,1,2),(0,3,1),(1,3,2),(2,3,0))

def ccx_inp(q,M,loads=None):
    B=q['bcs']; types={b['type'] for b in B}; mats=q['mats']
    assert not any(m.get('fl') for m in mats) and not types&{'inlet','pinlet','outlet'},'CalculiX does not solve fluid flow; use the multiphysics (Elmer) button'
    assert not types&{'volt','amp','psrc','imped'} and not is_mag(q) and not is_em(q),'electric, acoustic and magnetic problems run with the multiphysics (Elmer) button'
    heat=bool(types&{'temp','flux','conv'}); st=bool(types&{'fix','force','press','disp'})
    assert heat or st,'no boundary condition'
    assert not st or types&{'fix','disp'},'structural loads need a fixed or displaced face'
    assert not heat or types&{'temp','conv'},'heat needs a temperature or convection face'
    n_t=int(q.get('steps',1)); assert 1<=n_t<=40,'steps must be 1..40'
    contact=bool(q.get('contact'))
    hyper=[float(m.get('c10',0) or 0)>0 for m in mats]
    for m,hy in zip(mats,hyper):
        if hy: assert float(m.get('c01',0) or 0)>=0 and 0<=float(m['nu'])<0.5,'rubber: C01 must not be negative and Poisson ratio must be below 0.5'
        else: assert not float(m.get('c01',0) or 0),'rubber: C10 must be positive'
    large=contact or any(hyper)
    assert not any(hyper) or (not heat and n_t==1),'rubber analysis is static and mechanical: no thermal conditions, 1 step'
    # stiffness used for contact penalties: for rubber 6(C10+C01), not the unused Young modulus
    stiff=[6*(float(m['c10'])+float(m.get('c01',0) or 0)) if hy else float(m['E']) for m,hy in zip(mats,hyper)]
    if contact:
        assert len(M['tets'])>1,'contact needs at least two separate parts'
        assert not heat and n_t==1,'contact analysis is static and mechanical: no thermal conditions, 1 step'
        held={int(n) for b,F in zip(B,M['faces']) if b['type'] in ('fix','disp') for t in F for n in t}
        assert held,'contact: at least one part needs a fixed or displaced face'
    assert n_t==1 or (heat and q['dur']>0),'time steps need a thermal problem and a positive duration'
    pos=M['pos']; used=sorted({int(n) for t in M['tets'] for n in t.ravel()})
    o=['*NODE, NSET=NALL']+[f'{n},{pos[n][0]:.9g},{pos[n][1]:.9g},{pos[n][2]:.9g}' for n in used]
    eid=0; face={}
    for i,T in enumerate(M['tets']):
        o.append(f'*ELEMENT, TYPE=C3D10, ELSET=P{i+1}')
        for row in T:
            eid+=1; e=[int(row[j]) for j in C3D10]
            o.append(f'{eid},'+','.join(map(str,e[:9]))+f',\n{e[9]}')
            for k,f in enumerate(CFACES):
                key=frozenset(e[j] for j in f); face.setdefault(key,[]).append((eid,k+1,e[({0,1,2,3}-set(f)).pop()]))
    for i,m in enumerate(mats):
        if hyper[i]:
            c10,c01,nu=float(m['c10']),float(m.get('c01',0) or 0),min(float(m['nu']),0.49)   # nearer 0.5 quadratic tets lock
            D1=2/(2*(c10+c01)*2*(1+nu)/(3*(1-2*nu)))
            law=['*HYPERELASTIC, MOONEY-RIVLIN',f'{c10:.9g},{c01:.9g},{D1:.9g}'] if c01 else ['*HYPERELASTIC, NEO HOOKE',f'{c10:.9g},{D1:.9g}']
        else: law=['*ELASTIC',f"{m['E']},{m['nu']}"]
        o+= [f'*MATERIAL, NAME=M{i+1}']+law+['*DENSITY',f"{m['rho']*1e-12:.6g}",'*CONDUCTIVITY',f"{m['k']}",
             '*SPECIFIC HEAT',f"{m.get('cp',460)*1e6:.6g}"]
        if heat: o+=[f"*EXPANSION, ZERO={q['Tref']}",f"{m['alpha']}"]
        o+=[f'*SOLID SECTION, ELSET=P{i+1}, MATERIAL=M{i+1}']
    if heat: o+=['*INITIAL CONDITIONS, TYPE=TEMPERATURE',f"NALL,{q['Tref']}"]
    dload=[]; fix=set(); disp={}; temp={}; cload={n:np.array(v,float) for n,v in (loads or {}).items()}; cflux={}; film=[]
    for n,b in enumerate(B):
        t,v,F=b['type'],b['v'],M['faces'][n]
        assert len(F),f'condition {n+1}: the picked face has no mesh'
        ints=[]
        for tri in F:
            tri=[int(x) for x in tri]; X=np.array([pos[x] for x in tri])
            own=face.get(frozenset(tri[:3])); assert own,'surface mesh does not match the volume mesh'
            opp=np.array(pos[own[0][2]]); sign=1.0 if np.cross(X[1]-X[0],X[2]-X[0])@(X[:3].mean(0)-opp)>0 else -1.0
            ints.append((tri,own,[(N,nA*sign) for N,nA in tri6(X)]))
        area=sum(np.linalg.norm(nA) for _,_,g in ints for _,nA in g)
        for tri,own,g in ints:
            if t=='fix': fix.update(tri)
            elif t=='disp': disp.update({x:v for x in tri})
            elif t=='temp': temp.update({x:v[0] for x in tri})
            elif t=='conv': film.append(f'{own[0][0]},F{own[0][1]},{v[1]},{v[0]*1e-3:.9g}')
            elif t=='press' and large:   # element face load: follows the deforming surface
                dload.append(f'{own[0][0]},P{own[0][1]},{v[0]:.9g}')
            elif t in ('force','press','flux'):
                for N,nA in g:
                    dA=np.linalg.norm(nA)
                    for j,x in enumerate(tri):
                        if t=='flux': cflux[x]=cflux.get(x,0)+v[0]*1e-3*N[j]*dA
                        else:
                            vec=np.array(v,float)/area*dA if t=='force' else -v[0]*nA
                            cload[x]=cload.get(x,np.zeros(3))+N[j]*vec
    trans=n_t>1
    if contact:
        # surface-to-surface penalty contact between every two parts; the softer part is the slave
        for i,T in enumerate(M['tets']):
            own={int(n) for n in T.ravel()}
            o+=[f'*SURFACE, NAME=S{i+1}, TYPE=ELEMENT']+[f'{u[0][0]},S{u[0][1]}' for key,u in face.items() if len(u)==1 and key<=own]
        E=min(stiff); h=float(q['h']); mu=float(q.get('mu_c') or 0); assert 0<=mu<=2,'friction coefficient must be 0..2'
        for i,T in enumerate(M['tets']):
            own=sorted({int(n) for n in T.ravel()})
            if held&set(own): continue
            k=1e-4*stiff[i]*h/len(own)   # total stiffness per direction 1e-4*E*h: stops rigid drift, carries almost no load
            for a in (1,2,3):
                o+=[f'*ELEMENT, TYPE=SPRING1, ELSET=G{i+1}_{a}']+[f'{eid+j+1},{n}' for j,n in enumerate(own)]+[f'*SPRING, ELSET=G{i+1}_{a}',str(a),f'{k:.6g}']
                eid+=len(own)
        o+=['*SURFACE INTERACTION, NAME=SI','*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR',f'{20*E/h:.6g}']
        if mu: o+=['*FRICTION',f'{mu},{5*E/h:.6g}']
        for i in range(len(mats)):
            for j in range(i+1,len(mats)):
                a,b=(i,j) if stiff[i]<=stiff[j] else (j,i)
                o+=['*CONTACT PAIR, INTERACTION=SI, TYPE=SURFACE TO SURFACE',f'S{a+1},S{b+1}']
    o+=['*STEP, NLGEOM, INC=500' if large else '*STEP, INC=1000']
    proc='*STATIC' if not heat else ('*UNCOUPLED TEMPERATURE-DISPLACEMENT' if st else '*HEAT TRANSFER')+(', DIRECT' if trans else ', STEADY STATE')
    o+=[proc]+([f"{q['dur']/n_t:.9g},{q['dur']:.9g}"] if trans else [])+(['0.1,1.0'] if large else [])
    if fix or temp or disp:
        o+=['*BOUNDARY']+[f'{x},1,3' for x in sorted(fix)]+[f'{x},{a+1},{a+1},{v[a]:.9g}' for x,v in sorted(disp.items()) if x not in fix for a in range(3)]+[f'{x},11,11,{v}' for x,v in sorted(temp.items())]
    if contact and disp and (cload or dload):   # step 1 = assembly (displacements), step 2 = service loads
        o+=['*END STEP','*STEP, NLGEOM, INC=500','*STATIC','0.1,1.0']
    if dload: o+=['*DLOAD']+dload
    if cload: o+=['*CLOAD']+[f'{x},{a+1},{v[a]:.9g}' for x,v in sorted(cload.items()) for a in range(3) if abs(v[a])>1e-12]
    if cflux: o+=['*CFLUX']+[f'{x},11,{v:.9g}' for x,v in sorted(cflux.items())]
    if film: o+=['*FILM']+film
    o+=['*NODE FILE',','.join((['U'] if st else [])+(['NT'] if heat else []))]
    if st: o+=['*EL FILE','S']
    if contact: o+=['*CONTACT FILE','CDIS,CSTR']
    if contact:   # CalculiX's own total contact force; integrating the extrapolated nodal pressure can be far off
        for i in range(len(mats)):
            for j in range(i+1,len(mats)):
                a,b=(i,j) if stiff[i]<=stiff[j] else (j,i)
                o+=[f'*CONTACT PRINT, SLAVE=S{a+1}, MASTER=S{b+1}, TOTALS=ONLY','CF']
    o+=['*END STEP']
    return '\n'.join(o)+'\n'

def read_frd(txt):
    res={}; cur=None
    for ln in txt.splitlines():
        h=ln[:3]
        if h==' -4': cur={}; res.setdefault(ln.split()[1],[]).append(cur)
        elif h==' -3': cur=None
        elif h==' -1' and cur is not None:
            cur[int(ln[3:13])]=[float(ln[i:i+12]) for i in range(13,len(ln.rstrip()),12)]
    return res

def contact_forces(txt):
    # last static total of every contact pair from *CONTACT PRINT CF: (sum of normal forces N, area mm2)
    last={}; txt=txt.split('E I G E N V A L U E')[0]   # what follows belongs to mode shapes
    for m in re.finditer(r'statistics for slave set (\S+), master set (\S+) and time\s+(\S+)(.*?)area,\s+normal force[^\n]*\n\s*\n\s*(\S+)\s+(\S+)',txt,re.S):
        last[m.group(1),m.group(2)]=(abs(float(m.group(6))),float(m.group(5)))
    return sum(v[0] for v in last.values()),sum(v[1] for v in last.values())

def contact_total(M,cp,slaves):
    # integral of the contact pressure over the slave surfaces (N) and the loaded area (mm2)
    total=area=0.0
    for T in [M['tets'][i] for i in slaves]:
        for (a,b,c),_ in bfaces(T).values():
            v=[cp.get(n,0) for n in (a,b,c)]
            if any(v):
                mid={}
                for r in T:
                    if {a,b,c}<=set(int(x) for x in r[:4]):
                        for j,(x,y) in enumerate(MID): mid[frozenset((int(r[x]),int(r[y])))]=int(r[4+j])
                        break
                A=float(np.linalg.norm(area_vec(np.array([M['pos'][n] for n in (a,b,c)]))))
                # midside values: exact integral of a quadratic field on a flat triangle
                m=[cp.get(mid[frozenset(e)],0) for e in ((a,b),(b,c),(c,a))]
                total+=A*sum(m)/3; area+=A
    return total,area

def leak_path(T,cp,wet,dry,bonded,p):
    # walk over the outer surface of the seal from the pressurised faces; triangles with contact pressure above p
    # (or bonded to a fixed/displaced face) block the way. True = the low pressure side can be reached
    mid={}
    for r in T:
        for j,(a,b) in enumerate(MID): mid[frozenset((int(r[a]),int(r[b])))]=int(r[4+j])
    tri={k:v[0] for k,v in bfaces(T).items()}; edges={}
    for k,(a,b,c) in tri.items():
        for e in ((a,b),(b,c),(c,a)): edges.setdefault(frozenset(e),[]).append(k)
    def blocked(k):
        a,b,c=tri[k]
        return k in bonded or sum(cp.get(mid[frozenset(e)],0) for e in ((a,b),(b,c),(c,a)))/3>p
    todo=[k for k in wet if k in tri and not blocked(k)]; seen=set(todo)
    while todo:
        k=todo.pop(); a,b,c=tri[k]
        if k in dry: return True
        for e in ((a,b),(b,c),(c,a)):
            for j in edges[frozenset(e)]:
                if j not in seen and not blocked(j): seen.add(j); todo.append(j)
    return False

def seal_check(q,M,cp,out):
    B=q['bcs']
    corners=lambda *types:{frozenset(int(v) for v in t[:3]) for b,F in zip(B,M['faces']) if b['type'] in types for t in F}
    dry=corners('dry'); wet=corners('press')
    if not dry: return
    assert wet,'seal check: put the fluid pressure on the wetted faces of the seal'
    parts=[i for i,T in enumerate(M['tets']) if dry&set(bfaces(T)) and wet&set(bfaces(T))]
    assert len(parts)==1,'seal check: the pressure faces and the low pressure face must be on the same part (the seal)'
    i=parts[0]
    soft=lambda m:6*(float(m.get('c10',0) or 0)+float(m.get('c01',0) or 0)) or float(m['E'])
    assert all(soft(q['mats'][i])<soft(m) for j,m in enumerate(q['mats']) if j!=i),'seal check: the seal must be softer than every other part'
    p=max(float(b['v'][0]) for b in B if b['type']=='press')
    leak=leak_path(M['tets'][i],cp,wet,dry,corners('fix','disp'),p)
    out['stats']['seal']='open' if leak else 'closed'
    if leak: out['warn'].append(f'seal check: there is a path to the low pressure side where the contact pressure is not above {p:.3g} MPa')

def ccx_solve(q,M,out):
    frd,shapes=solve_modal(q,M,out) if int(q.get('modes') or 0) else (ccx_case('case',ccx_inp(q,M)),[])
    res=read_frd(frd); assert res,'CalculiX gave no result'
    used=sorted({int(n) for t in M['tets'] for n in t.ravel()}); ix={n:i for i,n in enumerate(used)}
    out['p']=np.array([M['pos'][n] for n in used]).round(5).ravel().tolist()
    out['t']=[ix[int(n)] for t in M['tets'] for row in t for n in row[:4]]
    tets=np.array(out['t']).reshape(-1,4); F=np.sort(tets[:,[0,1,2,0,3,1,1,3,2,2,3,0]].reshape(-1,3),axis=1)
    _,first,cnt=np.unique(F,axis=0,return_index=True,return_counts=True)
    out['f']=tets[:,[0,1,2,0,3,1,1,3,2,2,3,0]].reshape(-1,3)[first[cnt==1]].ravel().tolist()
    nfr=max(len(v) for v in res.values()); frames=[{} for _ in range(nfr)]
    def put(name,key,fn):
        for i,blk in enumerate(res.get(name,[])): frames[i][key]=[float(f'{fn(blk[n]):.5g}') for n in used]
    put('DISP','U',lambda u:float(np.linalg.norm(u[:3])))
    put('NDTEMP','T',lambda t:t[0])
    put('STRESS','S',lambda s:float(np.sqrt(0.5*((s[0]-s[1])**2+(s[1]-s[2])**2+(s[2]-s[0])**2)+3*(s[3]**2+s[4]**2+s[5]**2))))
    if any(float(m.get('c10',0) or 0)>0 for m in q['mats']): frames=frames[-1:]   # load increments, not time
    if q.get('contact'):
        cp={n:v[3] for n,v in (res.get('CONTACT') or [{}])[-1].items() if len(v)>3 and v[3]>0}
        frames=frames[-1:]; frames[0]['CP']=[float(f'{cp.get(n,0):.5g}') for n in used]
        stiff=max(range(len(M['tets'])),key=lambda i:(6*(float(q['mats'][i].get('c10',0) or 0)+float(q['mats'][i].get('c01',0) or 0)) or float(q['mats'][i]['E']),i))   # never a slave: counting it too doubles the force
        name='case.dat' if os.path.exists('case.dat') else 'modal.dat'
        total,area=contact_forces(open(name).read())
        out['stats'].update(cforce=total,cpmean=total/area if area else 0,cpmax=max(cp.values(),default=0),
                            pfmax=max([float(b['v'][0]) for b in q['bcs'] if b['type']=='press'],default=0))
        if not cp: out['warn'].append('no contact: the parts do not touch')
        if {int(n) for b,F in zip(q['bcs'],M['faces']) if b['type']=='press' for t in F for n in t}&set(cp):
            out['warn'].append('a pressure face is (partly) in contact: the wetted region is not updated, pick only faces the fluid really reaches')
        seal_check(q,M,cp,out)
        held={int(n) for b,F in zip(q['bcs'],M['faces']) if b['type'] in ('fix','disp') for t in F for n in t}
        if any(not held&{int(n) for n in T.ravel()} for T in M['tets']): out['warn'].append('a free part is held only by contact and very soft stabilising springs')
    if q.get('contact'): frames[-1]['Ph']=[float(f'{-sum(res["STRESS"][-1][n][:3])/3:.5g}') for n in used]
    dyn=float(q.get('dyn_t') or 0)
    if dyn: frames,dtimes=solve_dyn(q,M,out,used)
    add_modes(frames,shapes,used)
    out['frames']=frames
    out['times']=[q['dur']/q['steps']*(i+1) for i in range(nfr)] if q['steps']>1 else [0]
    if dyn: out['times']=dtimes

# ---- two-way FSI with fluid remeshing (large deformation): Elmer flow <-> CalculiX NLGEOM ----
MID=((0,1),(1,2),(2,0),(3,0),(2,3),(1,3))   # gmsh 10-node tet, nodes 4..9
TF=((0,1,2,3),(0,3,1,2),(1,3,2,0),(2,3,0,1))  # face corners + opposite corner

def bfaces(T):
    # boundary faces of tets: {corner set: (3 corners, opposite node)}
    F={}
    for row in T:
        for a,b,c,d in TF:
            k=frozenset((int(row[a]),int(row[b]),int(row[c])))
            if k in F: del F[k]
            else: F[k]=((int(row[a]),int(row[b]),int(row[c])),int(row[d]))
    return F

def split4(T):
    # quadratic tet boundary -> 4 linear triangles per face, oriented outward
    mid={}; 
    for r in T:
        for j,(a,b) in enumerate(MID): mid[frozenset((int(r[a]),int(r[b])))]=int(r[4+j])
    out={}
    for k,((a,b,c),_) in bfaces(T).items():
        x,y,z=(mid[frozenset(e)] for e in ((a,b),(b,c),(c,a)))
        out[k]=((a,x,z),(x,b,y),(z,y,c),(x,y,z))
    return out

def area_vec(X): return 0.5*np.cross(X[1]-X[0],X[2]-X[0])

def traction(P,T,u,p,mu,tris):
    # force (N) of the fluid on each wall triangle (node ids of the fluid mesh, P in m)
    own={}
    for row in T:
        for a,b,c,d in TF: own[frozenset((row[a],row[b],row[c]))]=(row,row[d])
    out=[]
    for tri in tris:
        row,opp=own[frozenset(tri)]; X=P[list(tri)]; n=area_vec(X)
        if n@(P[opp]-X[0])>0: n=-n           # outward from the fluid
        G=np.linalg.solve(P[row[1:]]-P[row[0]],u[row[1:]]-u[row[0]]).T   # du_i/dx_j
        out.append(p[list(tri)].mean()*n-mu*(G+G.T)@n)
    return np.array(out)

def shells(tris):
    # connected component of every surface triangle
    root={}
    def find(a):
        while root.setdefault(a,a)!=a: root[a]=root[root[a]]; a=root[a]
        return a
    for a,b,c in tris: root[find(a)]=find(b); root[find(c)]=find(b)
    return [find(t[0]) for t in tris]

def volumes(X,tris,shell):
    # nesting of closed shells -> [[outer, hole, ...], ...]
    T=np.array(tris); S=np.array(shell); names=sorted(set(shell))
    def inside(p,k):   # ray crossing parity (independent of triangle orientation); skewed ray avoids edges
        D=np.array([0.5718,0.6123,0.5467]); a,b,c=(X[T[S==k][:,i]] for i in range(3))
        e1=b-a; e2=c-a; h=np.cross(D,e2); det=(e1*h).sum(1); ok=np.abs(det)>1e-12
        t=p-a[ok]; e1,e2,h,det=e1[ok],e2[ok],h[ok],det[ok]
        u=(t*h).sum(1)/det; q=np.cross(t,e1); v=(q@D)/det; dist=(e2*q).sum(1)/det
        return int(((u>=0)&(v>=0)&(u+v<=1)&(dist>0)).sum())%2==1
    up={k:[j for j in names if j!=k and inside(X[T[S==k][0,0]],j)] for k in names}
    return [[k]+[j for j in names if k in up[j] and len(up[j])==len(up[k])+1] for k in names if len(up[k])%2==0]

def wall_space(X,walls):
    # for every wall node, the directions it may move in without leaving the wall:
    # 2 on a face, 1 along a sharp edge, 0 at a corner
    N={}
    for t in walls:
        n=area_vec(X[list(t)]); n=n/max(np.linalg.norm(n),1e-30)
        for v in t: N.setdefault(int(v),[]).append(n)
    out={}
    for v,ns in N.items():
        cl=[]
        for n in ns:
            for c in cl:
                if n@c[0]>0.82*np.linalg.norm(c[0]): c[0]=c[0]+n; break   # within ~35 degrees: same face
            else: cl.append([n.copy()])
        M=np.array([c[0]/np.linalg.norm(c[0]) for c in cl])
        _,sv,Vt=np.linalg.svd(M); rank=int((sv>0.2).sum())
        out[v]=(Vt[rank:].T, Vt[0] if rank==1 else None)
    return out

def morph_walls(X0,tris,inter,dI):
    # move the whole fluid surface: interface nodes follow the solid (kept on the wall plane where they
    # touch a wall), all other wall nodes slide on the wall by harmonic smoothing, in small sub-steps
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    key={frozenset(int(v) for v in t) for t in inter}
    walls=[t for t in tris if frozenset(int(v) for v in t) not in key]
    ids=np.array(sorted({int(v) for t in tris for v in t})); ix={v:i for i,v in enumerate(ids)}
    T=np.array([[ix[int(v)] for v in t] for t in tris]); n=len(ids)
    E=np.unique(np.sort(T[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
    inodes={int(v) for t in inter for v in t}
    space=wall_space(X0,walls)
    step=0.35*np.median(np.linalg.norm(X0[ids[E[:,0]]]-X0[ids[E[:,1]]],axis=1))
    far=max(np.linalg.norm(dI[v]) for v in inodes)
    nsub=int(min(40,max(1,np.ceil(far/step))))
    X=X0.copy()
    for k in range(nsub):
        space=wall_space(X,walls)
        rows=[]; cols=[]; val=[]; nfree=0; uD=np.zeros((n,3))
        for i,v in enumerate(ids):
            v=int(v)
            if v in inodes:
                du=(X0[v]+dI[v]*(k+1)/nsub)-X[v]
                if v in space: B=space[v][0]; du=B@(B.T@du)
                uD[i]=du; continue
            B=space[v][0] if v in space else np.eye(3)
            for c in range(B.shape[1]):
                for a in range(3): rows.append(3*i+a); cols.append(nfree); val.append(B[a,c])
                nfree+=1
        P=X[ids]; w=1/np.maximum(((P[E[:,0]]-P[E[:,1]])**2).sum(1),1e-12)
        i,j=E[:,0],E[:,1]
        L=sparse.coo_matrix((np.r_[w,w,-w,-w],(np.r_[i,j,i,j],np.r_[i,j,j,i])),shape=(n,n)).tocsr()
        u=uD.copy()
        if nfree:
            K=sparse.kron(L,sparse.identity(3),format='csr')
            Q=sparse.csr_matrix((val,(rows,cols)),shape=(3*n,nfree))
            x=spsolve((Q.T@K@Q+1e-12*w.max()*sparse.identity(nfree)).tocsc(),-(Q.T@(K@uD.ravel())))
            u+=(Q@np.atleast_1d(x)).reshape(n,3)
        X[ids]+=u
    # curved walls: bring sliding nodes back onto the original surface
    W=np.array([[int(v) for v in t] for t in walls]); C=X0[W].mean(1); tree=cKDTree(C)
    A=np.cross(X0[W[:,1]]-X0[W[:,0]],X0[W[:,2]]-X0[W[:,0]]); A/=np.maximum(np.linalg.norm(A,axis=1),1e-30)[:,None]
    for v,(B,nv) in wall_space(X,walls).items():
        if v in inodes or nv is None or np.allclose(X[v],X0[v]): continue
        _,near_=tree.query(X[v],k=min(12,len(W)))
        for t in np.atleast_1d(near_):
            p,q,r=X0[W[t]]; m=A[t]
            if abs(m@nv)<0.82: continue
            y=X[v]-((X[v]-p)@m)*m
            s=[np.cross(b-a,y-a)@m for a,b in ((p,q),(q,r),(r,p))]
            if min(s)>=-1e-9: X[v]=y; break
    return X

def folded(X0,X,tris):
    # number of surface triangles that collapsed or turned over
    T=np.array([[int(v) for v in t] for t in tris])
    a=np.cross(X0[T[:,1]]-X0[T[:,0]],X0[T[:,2]]-X0[T[:,0]]); b=np.cross(X[T[:,1]]-X[T[:,0]],X[T[:,2]]-X[T[:,0]])
    la=np.linalg.norm(a,axis=1); lb=np.linalg.norm(b,axis=1)
    return int(((lb<0.02*la)|((a*b).sum(1)<-0.2*la*lb)).sum())

def fold_info(X0,X,tris,inter,d,good,pairs,bpairs):
    # where the surface folds: shown in the error text to find the cause
    T=np.array([[int(v) for v in t] for t in tris]); key={frozenset(int(v) for v in t) for t in inter}
    a=np.cross(X0[T[:,1]]-X0[T[:,0]],X0[T[:,2]]-X0[T[:,0]]); b=np.cross(X[T[:,1]]-X[T[:,0]],X[T[:,2]]-X[T[:,0]])
    la=np.linalg.norm(a,axis=1); lb=np.linalg.norm(b,axis=1)
    bad=np.flatnonzero((lb<0.02*la)|((a*b).sum(1)<-0.2*la*lb))
    where=['%s at %s area ratio %.3g'%('solid' if frozenset(T[i].tolist()) in key else 'wall',np.round(X[T[i]].mean(0),2).tolist(),lb[i]/max(la[i],1e-30)) for i in bad[:6]]
    return f'{len(bad)} folded triangles; step from last good shape {np.abs(d-good).max():.3g} mm; wall pairs {len(pairs)}, solid pairs {len(bpairs)}; '+'; '.join(where)

def repair_walls(X0,X,tris,tags,inter):
    # re-triangulate squeezed FLAT wall regions: remove a free wall node (edge collapse) or swap a diagonal (edge flip).
    # Interface triangles are never touched. Returns triangles, tags and the number of triangles still folded
    T=[[int(v) for v in t] for t in tris]; G=list(tags); key={frozenset(int(v) for v in t) for t in inter}
    fixed={int(v) for t in inter for v in t}
    def unit(a): return a/max(np.linalg.norm(a),1e-30)
    R=[unit(area_vec(X0[t])) for t in T]                    # reference normal of every triangle
    wall=[frozenset(t) not in key for t in T]; new=[False]*len(T); alive=[True]*len(T)
    around={}
    for i,t in enumerate(T):
        for v in t: around.setdefault(v,set()).add(i)
    def qual(t,n):   # signed shape quality: 1 equilateral, <=0 collapsed or inverted
        a,b,c=X[t[0]],X[t[1]],X[t[2]]
        s=((b-a)@(b-a))+((c-b)@(c-b))+((a-c)@(a-c))
        return float(np.cross(b-a,c-a)@n)*2*3**0.5/max(s,1e-30)
    def bad(i):
        if new[i]: return qual(T[i],R[i])<0.05
        a=area_vec(X0[T[i]]); b=area_vec(X[T[i]]); la=np.linalg.norm(a); lb=np.linalg.norm(b)
        return lb<0.02*la or a@b<-0.2*la*lb
    def same(i,j): return wall[i] and wall[j] and G[i]==G[j] and R[i]@R[j]>0.999
    def put(i,t):
        for v in T[i]: around[v].discard(i)
        T[i]=t; new[i]=True
        for v in t: around[v].add(i)
    def collapses(v):   # moves that remove the free node v
        S=list(around[v])
        if v in fixed or not S or not all(same(S[0],i) for i in S): return
        nb={}
        for i in S:
            for u in T[i]:
                if u!=v: nb[u]=nb.get(u,0)+1
        if any(c!=2 for c in nb.values()): return           # node on the border of the region
        for u in nb:
            gone=[i for i in S if u in T[i]]; keep=[i for i in S if u not in T[i]]
            other={x for i in gone for x in T[i]}-{u,v}
            if len(gone)!=2 or {x for i in around[u] for x in T[i]}&set(nb)-{u}!=other: continue   # link condition
            ch={i:[u if x==v else x for x in T[i]] for i in keep}
            yield min([qual(t,R[i]) for i,t in ch.items()]),min(qual(T[i],R[i]) for i in S),ch,gone
    def flips(i):
        for k in range(3):
            a,b,c=T[i][k],T[i][(k+1)%3],T[i][(k+2)%3]
            for j in around[a]&around[b]-{i}:
                if not same(i,j): continue
                d=next(x for x in T[j] if x not in (a,b))
                if around[c]&around[d]: continue             # the new edge exists already
                ch={i:[a,d,c],j:[d,b,c]}
                yield min(qual(t,R[i]) for t in ch.values()),min(qual(T[i],R[i]),qual(T[j],R[j])),ch,[]
    for _ in range(4*len(T)):
        todo=[i for i in range(len(T)) if alive[i] and wall[i] and bad(i)]
        best=None
        for i in todo:
            near={v for x in T[i] for j in around[x] for v in T[j]}
            for q,old,ch,gone in [m for v in near for m in collapses(v)]+list(flips(i)):
                touched=set(ch)|set(gone)
                # must improve the worst triangle of the patch and touch a folded one
                if q>old+1e-9 and any(j in todo for j in touched) and (best is None or q-old>best[0]): best=(q-old,ch,gone)
            if best: break
        if not best: break
        _,ch,gone=best
        for i in gone:
            for v in T[i]: around[v].discard(i)
            alive[i]=False
        for i,t in ch.items(): put(i,t)
    left=sum(bad(i) for i in range(len(T)) if alive[i])
    return [tuple(t) for i,t in enumerate(T) if alive[i]],[g for i,g in enumerate(G) if alive[i]],left

def fluid_mesh(X,tris,tags,h):
    # new volume mesh inside the (deformed) surface triangulation; returns nodes of the surface unchanged
    ids=sorted({n for t in tris for n in t}); ix={n:i+1 for i,n in enumerate(ids)}
    # one gmsh surface per (connected shell, boundary group): a shell may be a hole or a second fluid region
    shell=shells(tris); ent={}
    for k,g in zip(shell,tags): ent.setdefault((k,g),len(ent)+1)
    elem=[ent[(k,g)] for k,g in zip(shell,tags)]
    o=['$MeshFormat','2.2 0 8','$EndMeshFormat','$Nodes',str(len(ids))]+[f'{ix[n]} '+' '.join(f'{v:.12g}' for v in X[n]) for n in ids]
    o+=['$EndNodes','$Elements',str(len(tris))]+[f'{i+1} 2 2 {g} {e} '+' '.join(str(ix[n]) for n in t) for i,(t,g,e) in enumerate(zip(tris,tags,elem))]+['$EndElements']
    open('s.msh','w').write('\n'.join(o)+'\n')
    gmsh.initialize(); gmsh.merge('s.msh')
    loop={k:gmsh.model.geo.addSurfaceLoop([e for (j,_),e in ent.items() if j==k]) for k in set(shell)}
    vols=[gmsh.model.geo.addVolume([loop[k] for k in v]) for v in volumes(X,tris,shell)]
    gmsh.model.geo.synchronize()
    gmsh.model.removePhysicalGroups()   # groups read from s.msh would clash with the same tags below
    gmsh.model.addPhysicalGroup(3,vols,1)
    for g in sorted(set(tags)): gmsh.model.addPhysicalGroup(2,[e for (_,j),e in ent.items() if j==g],g)
    gmsh.option.setNumber('Mesh.MeshSizeMax',h); gmsh.option.setNumber('Mesh.MshFileVersion',2.2)
    gmsh.model.mesh.generate(3); gmsh.write('p.msh'); gmsh.finalize()

def flow_change(out):
    # (number of nonlinear iterations, last relative change) of the flow solver
    r=re.findall(r'ComputeChange: NS \(ITER=\d+\) \(NRM,RELC\): \(\s*\S+\s+(\S+)\s*\) :: navier-stokes',out,re.I)
    return len(r),(float(r[-1]) if r else None)

def flow_solve(q,X,tris,tags,areas,seal=None):
    # steady laminar flow on a fresh mesh; X in mm
    t0=time.time(); fluid_mesh(X,tris,tags,float(q['h'])); t1=time.time()
    run(['ElmerGrid','14','2','p.msh','-out','p','-scale','0.001','0.001','0.001'])
    B=q['bcs']; st={}
    keys=[(n,) for n in range(len(B))]+[(len(B),)]
    nn=int(open('p/mesh.header').readline().split()[0])   # size of the fluid mesh only: direct solver while it is small
    text=sif(q,nn,keys,areas,st)
    st['sealed']=0
    if seal:
        pts_,surfaces,gmin=seal
        st['sealed']=block_gap(pts_,[(X[t[:,0]],X[t[:,1]],X[t[:,2]]) for t in surfaces],gmin,float(q['h']))
        if st['sealed']:
            m=q['mats'][0]; mu=float(m.get('mu',0.001)); drag=200*mu/(gmin*1e-3)**2
            text+=(f"\nBody 2\n Target Bodies(1) = 2\n Equation = 1\n Material = 2\nEnd\nMaterial 2\n Density = {m['rho']}\n Viscosity = {mu}\n"
                   f" Porous Media = Logical True\n Porous Resistivity = Real {drag:.6g}\nEnd\n")
    open('case.sif','w').write(text)
    import glob
    for fn in glob.glob('**/case*.vtu',recursive=True): os.remove(fn)
    out=run(['ElmerSolver','case.sif']); its=flow_change(out)[0]
    st.update(nodes=nn,its=its,t_mesh=t1-t0,t_flow=time.time()-t1)
    fn=sorted(glob.glob('**/case*.vtu',recursive=True))[-1]
    P,T,f=read_vtu(fn)
    assert 'velocity' in f and 'pressure' in f,'the flow result has no velocity/pressure'
    return P,T,f,st

# ---- contact: solid against walls (also sharp edges / small obstacles) and solid against solid ----
def closest_points(x,A,B,C):
    # closest point of every triangle (A,B,C) to point x, with its barycentric weights
    ab=B-A; ac=C-A; ap=x-A; bp=x-B; cp=x-C; dot=lambda u,v:(u*v).sum(1)
    d1,d2,d3,d4,d5,d6=dot(ab,ap),dot(ac,ap),dot(ab,bp),dot(ac,bp),dot(ab,cp),dot(ac,cp)
    va=d3*d6-d5*d4; vb=d5*d2-d1*d6; vc=d1*d4-d3*d2
    div=lambda n,d:n/np.where(np.abs(d)<1e-30,1e-30,d)
    den=va+vb+vc; v=div(vb,den); w=div(vc,den)
    W=np.stack([1-v-w,v,w],1); done=np.zeros(len(A),bool)
    def region(mask,w0,w1,w2):
        m=mask&~done
        W[m]=np.stack([w0,w1,w2],1)[m]; done[m]=True
    z=np.zeros(len(A)); o=z+1
    region((d1<=0)&(d2<=0),o,z,z); region((d3>=0)&(d4<=d3),z,o,z); region((d6>=0)&(d5<=d6),z,z,o)
    t=div(d1,d1-d3); region((vc<=0)&(d1>=0)&(d3<=0),1-t,t,z)
    t=div(d2,d2-d6); region((vb<=0)&(d2>=0)&(d6<=0),1-t,z,t)
    t=div(d4-d3,(d4-d3)+(d5-d6)); region((va<=0)&(d4>=d3)&(d5>=d6),z,1-t,t)
    return W[:,:1]*A+W[:,1:2]*B+W[:,2:]*C, W

def inward(X,faces):
    # faces: (corner ids, node on the inner side) -> corner ids and normals pointing to that side
    T=np.array([list(t) for t,_ in faces]); O=np.array([o for _,o in faces])
    m=np.cross(X[T[:,1]]-X[T[:,0]],X[T[:,2]]-X[T[:,0]]); m/=np.maximum(np.linalg.norm(m,axis=1),1e-30)[:,None]
    return T,np.where((((X[O]-X[T[:,0]])*m).sum(1)<0)[:,None],-m,m)

def allowed(g,gmin): return g-gmin if g>gmin else 0.5*max(g,0.0)

def open_gap(X0,d,pairs,bp,gs,gmin):
    # the shape handed to the fluid mesher: the solid may (nearly) touch, but the mesh needs room for cells in the
    # contact. Contact nodes are moved back to gmin; that sliver is closed by the porous layer
    f=d.copy(); extra=gmin-gs
    if extra<=0: return f
    for v,n,c in pairs:
        cf=max(c-extra,0.0)
        short=-(f[v]@n)-cf
        if short>0: f[v]+=short*n
    for v,t,w,g0 in bp:
        r=(X0[v]+d[v])-w@(X0[t]+d[t]); dist=np.linalg.norm(r)
        want=min(gmin,g0)
        if 1e-9<dist<want: f[v]+=0.5*(want-dist)*r/dist
    return f

def wall_pairs(X0,Xc,walls,faces_s,nodes,gmin,reach,gs=None):
    gs=gmin if gs is None else gs
    # walls: fluid-side oriented wall triangles; faces_s: solid surface triangles (for wall edges).
    # pair = (node, unit normal wall->node, travel allowed towards the wall)
    T,m=inward(X0,walls); A,B,C=X0[T[:,0]],X0[T[:,1]],X0[T[:,2]]
    # rim = where the wall mesh meets the solid: that edge is a cut in the mesh, not an obstacle. A solid sliding
    # along a side wall must only be held in the wall's normal direction there
    edges=lambda F:{frozenset((int(t[i]),int(t[j]))) for t in F for i,j in ((0,1),(1,2),(2,0))}
    rim=edges(T)&edges([list(t) for t in faces_s]); rimv={v for e in rim for v in e}
    def on_rim(i,w):
        on=[int(T[i,j]) for j in range(3) if w[j]>1e-6]
        return (len(on)==1 and on[0] in rimv) or (len(on)==2 and frozenset(on) in rim)
    RA=np.array([X0[min(e)] for e in rim]).reshape(-1,3); RD=np.array([X0[max(e)] for e in rim]).reshape(-1,3)-RA
    def rimdist(p):
        if not len(RA): return np.inf
        t=np.clip(((p-RA)*RD).sum(1)/np.maximum((RD*RD).sum(1),1e-30),0,1)
        return float(np.linalg.norm(p-RA-t[:,None]*RD,axis=1).min())
    around={}
    for i,t in enumerate(T):
        for k in t: around.setdefault(int(k),set()).add(i)
    def local(i,w,dist):
        # a point on a triangle's edge or corner counts only if no triangle sharing it comes closer:
        # otherwise it is just a seam inside a flat wall and its slanted direction is not a real obstacle
        on=[int(T[i,j]) for j in range(3) if w[j]>1e-6]
        return len(on)==3 or min(dist[k] for k in set.intersection(*(around[v] for v in on)))>dist[i]-1e-6*gmin
    out=[]
    for v in nodes:
        q,W=closest_points(Xc[v],A,B,C); r=Xc[v]-q; dist=np.linalg.norm(r,axis=1)
        touch=[m[i] for i in np.flatnonzero(dist<0.02*gmin)]
        front=(r*m).sum(1)>0
        seen=[]
        for i in np.flatnonzero((dist>=0.02*gmin)&(dist<reach)&front)[np.argsort(dist[(dist>=0.02*gmin)&(dist<reach)&front])]:
            n=r[i]/dist[i]
            if any(abs(m[i]@t)>0.82 for t in touch) or any(n@k>0.82 for k in seen): continue
            if not local(i,W[i],dist) or (n@m[i]<0.99 and on_rim(i,W[i])): continue
            # no gap rule between the root of a solid and the surface it is mounted on
            if rimdist(X0[v])<2*gmin and rimdist(q[i])<2*gmin: continue
            seen.append(n); out.append((int(v),n,allowed(float((X0[v]-q[i])@n),gs)))
            if len(seen)==6: break
    # sharp wall edges and small obstacles can poke between solid nodes: test them against the solid faces
    sharp=[v for v,(Bs,_) in wall_space(X0,[t for t,_ in walls]).items() if Bs.shape[1]<2 and v not in rimv]
    if sharp and len(faces_s):
        F=np.array([list(t) for t in faces_s]); FA,FB,FC=Xc[F[:,0]],Xc[F[:,1]],Xc[F[:,2]]
        onset=set(int(k) for k in nodes); done=set()
        for w in sharp:
            q,W=closest_points(X0[w],FA,FB,FC); r=q-X0[w]; dist=np.linalg.norm(r,axis=1); i=int(np.argmin(dist))
            if not 0.02*gmin<dist[i]<reach: continue
            n=r[i]/dist[i]
            for j,v in enumerate(F[i]):
                v=int(v)
                if W[i,j]>0.1 and v in onset and (v,w) not in done:
                    done.add((v,w)); out.append((v,n,allowed(float((X0[v]-X0[w])@n),gs)))
    return out

def body_pairs(X0,Xc,bodies,gmin,reach):
    # solid-solid: bodies = list of surface faces (corner ids, inner node) of each solid part
    # pair = (node, corner ids of the other face, weights, reference gap)
    out=[]; nd=[{int(v) for t,_ in F for v in t} for F in bodies]
    for i in range(len(bodies)):
        for j in range(len(bodies)):
            if i==j: continue
            T,m=inward(X0,bodies[j]); A,B,C=Xc[T[:,0]],Xc[T[:,1]],Xc[T[:,2]]
            ref=np.cross(X0[T[:,1]]-X0[T[:,0]],X0[T[:,2]]-X0[T[:,0]])
            mc=-np.sign((ref*m).sum(1))[:,None]*np.cross(B-A,C-A)      # deformed outward normals of body j
            for v in sorted(nd[i]-nd[j]):
                q,W=closest_points(Xc[v],A,B,C); r=Xc[v]-q; dist=np.linalg.norm(r,axis=1); k=int(np.argmin(dist))
                if not dist[k]<reach or r[k]@mc[k]<0: continue    # far, or on the inner side
                g0=float(np.linalg.norm(X0[v]-W[k]@X0[T[k]]))
                if g0>0.05*gmin: out.append((v,T[k].copy(),W[k].copy(),g0))
    return out

def add_contact(inp,pairs,bpairs,X,first_node,first_elem,k):
    # one-sided stiff springs: to a far fixed anchor (walls) or to a tied point on the other solid
    L=1000.0; d=0.1; nodes=[]; elems=[]; fix=[]; eqs=[]; a=first_node; e=first_elem
    def spring(n1,n2,c):
        nonlocal e
        elems.extend([f'*ELEMENT, TYPE=SPRINGA, ELSET=CS{e}',f'{e},{n1},{n2}',f'*SPRING, ELSET=CS{e}, NONLINEAR',
                      # the force rises quadratically over the first d mm: a sharp kink makes Newton oscillate
                      f'{-k*(100-d/2):.9e},{-c-100:.9e}']
                     +[f'{-k*d*u*u/2:.9e},{-c-u*d:.9e}' for u in (1,0.75,0.5,0.25)]
                     +[f'0.0,{-c:.9e}','0.0,1000.0'])
        e+=1
    for v,n,c in pairs:
        x=X[v]-n*L; nodes.append(f'{a},{x[0]:.12g},{x[1]:.12g},{x[2]:.12g}'); fix.append(f'{a},1,3'); spring(a,v,c); a+=1
    # body springs are as long as the wall ones and keep the normal n; only their anchor moves with the other body.
    # (a short compressed spring has a negative sideways stiffness F/length, which made Newton diverge)
    for v,t,w,n,c in bpairs:
        x=X[v]-n*L; nodes.append(f'{a},{x[0]:.12g},{x[1]:.12g},{x[2]:.12g}')
        use=[(int(n),float(c)) for n,c in zip(t,w) if c>1e-6]
        for dof in (1,2,3):
            terms=[f'{a},{dof},1.']+[f'{n},{dof},{-c:.9g}' for n,c in use]
            eqs+=['*EQUATION',str(len(terms)),','.join(terms)]
        spring(a,v,c); a+=1
    inp=inp.replace('*MATERIAL','\n'.join(['*NODE']+nodes+elems+eqs)+'\n*MATERIAL',1)
    return inp.replace('*NODE FILE','\n'.join(['*BOUNDARY']+fix)+'\n*NODE FILE',1) if fix else inp

def contact_pressure(use,buse,k,U,tris,X):
    # forces of the one-sided springs of add_contact (same force law) over the nodal area of the solid surface.
    # N and mm, so pressure is MPa. Returns total force, mean pressure and {node: pressure}
    d=0.1
    def law(p): return 0.0 if p<=0 else k*p*p/(2*d) if p<d else k*(p-d/2)
    force={}; total=0.0
    for v,n,c in use:
        f=law(-float(U[v]@n)-c)
        if f>0: force[v]=force.get(v,0)+f; total+=f
    for v,t,w,n,c in buse:
        f=law(-float((U[v]-w@U[t])@n)-c)
        if f>0:
            total+=f; force[v]=force.get(v,0)+f
            for j,x in zip(t,w): force[int(j)]=force.get(int(j),0)+float(x)*f   # reaction on the other solid
    area={}
    for t in tris:
        a=float(np.linalg.norm(area_vec(X[list(t)])))/3
        for v in t: area[int(v)]=area.get(int(v),0)+a
    p={v:f/area[v] for v,f in force.items() if f>0 and area.get(v,0)>0}
    wet=sum(area[v] for v in p)
    mean=sum(p[v]*area[v] for v in p)/wet if wet else 0.0
    return total,mean,p

def block_gap(points,groups,gmin,h):
    # make the fluid tets of a contact gap porous (Darcy drag), so that the gap is (nearly) sealed.
    # groups: one (A,B,C) triangle set per obstacle (fixed walls, each solid). A tet is in a gap when two
    # different obstacles face each other across it (also solid against solid, far from any wall)
    nodes={}
    for ln in open('p/mesh.nodes'):
        w=ln.split(); nodes[w[0]]=(float(w[2])*1000,float(w[3])*1000,float(w[4])*1000)
    rows=[ln.split() for ln in open('p/mesh.elements')]
    cen=np.array([np.mean([nodes[n] for n in r[3:7]],axis=0) for r in rows])
    near=cKDTree(points).query(cen)[0]<h
    hit=0
    V=np.array([[nodes[n] for n in r[3:7]] for r in rows]); inv=np.linalg.pinv((V[:,1:]-V[:,:1]).transpose(0,2,1))
    for p in points:
        found=[]
        for A,B,C in groups:
            q,_=closest_points(p,A,B,C); dist=np.linalg.norm(q-p,axis=1); k=int(np.argmin(dist))
            found.append((float(dist[k]),q[k]))
        found.sort(key=lambda x:x[0])
        if len(found)<2 or not found[1][0]<1.8*gmin: continue
        for f in (0.25,0.5,0.75):
            L=np.einsum('nij,nj->ni',inv,p+f*(found[1][1]-p)-V[:,0])
            for i in np.flatnonzero((L>=-1e-6).all(1)&(L.sum(1)<=1+1e-6))[:1]:
                if rows[i][1]!='2': rows[i][1]='2'; hit+=1
    for i in np.flatnonzero(near):
        found=[]
        for A,B,C in groups:
            q,_=closest_points(cen[i],A,B,C); r=q-cen[i]; dist=np.linalg.norm(r,axis=1); k=int(np.argmin(dist))
            found.append((float(dist[k]),r[k]/max(dist[k],1e-30)))
        if any(a[0]+b[0]<1.5*gmin and a[1]@b[1]<-0.3 for j,a in enumerate(found) for b in found[j+1:]):
            hit+=rows[i][1]!='2'; rows[i][1]='2'
    if hit: open('p/mesh.elements','w').write(''.join(' '.join(r)+'\n' for r in rows))
    return hit

def iqn_step(hist,d,new,inodes,om=0.5,window=8):
    # interface quasi-Newton (IQN-ILS): learns the fluid-solid response from the last iterations
    r=(new-d)[inodes].ravel()
    if hist and np.linalg.norm(r)>2*np.linalg.norm(hist[-1][0]): del hist[:]   # the response changed: start again
    hist.append((r,new.copy())); del hist[:-window-1]
    relaxed=d+om*(new-d)
    if len(hist)<2: return relaxed
    V=np.array([hist[k+1][0]-hist[k][0] for k in range(len(hist)-1)]).T
    al=np.linalg.lstsq(V,r,rcond=1e-6)[0]
    out=new-sum(a*(hist[k+1][1]-hist[k][1]) for k,a in enumerate(al))
    if not np.isfinite(out).all() or np.abs(out-d).max()>3*np.abs(new-d).max():
        del hist[:-1]; return relaxed
    return out

def solve_fsi_remesh(q,M):
    mats=q['mats']; B=q['bcs']
    assert int(q.get('steps',1))==1,'remeshing FSI is steady: set time steps to 1'
    assert not q.get('turb'),'remeshing FSI is laminar: switch the turbulence model off'
    assert not any(float(m.get('c10',0) or 0) for m in mats),'rubber material is not supported in remeshing FSI yet'
    fl=[i for i,m in enumerate(mats) if m.get('fl')]; so=[i for i,m in enumerate(mats) if not m.get('fl')]
    assert fl and so,'FSI needs a fluid part and a solid part'
    io=[n for n,b in enumerate(B) if b['type'] in ('inlet','pinlet','outlet')]
    sb=[n for n,b in enumerate(B) if b['type'] in ('fix','force','press')]
    assert len(io)+len(sb)==len(B),'remeshing FSI takes only inlet, outlet, fix, force and pressure conditions'
    kinds={B[n]['type'] for n in io}
    assert kinds&{'inlet','pinlet'} and 'outlet' in kinds and 'fix' in {B[n]['type'] for n in sb},'needs inlet, outlet and a fixed face'
    TFl=np.concatenate([M['tets'][i] for i in fl]); TSo=np.concatenate([M['tets'][i] for i in so])
    X0=np.zeros((max(M['pos'])+1,3))
    for n,x in M['pos'].items(): X0[n]=x
    fs=split4(TFl); ss=split4(TSo)
    ioface={frozenset(int(v) for v in t[:3]):k for k,n in enumerate(io) for t in M['faces'][n]}
    wall=len(io); tris=[]; tags=[]; inter=[]
    for k,sub in fs.items():
        for t in sub:
            tris.append(t); tags.append(ioface.get(k,wall)+1)
            if k in ss: inter.append(t)
    assert inter,'the fluid and solid parts do not touch'
    inodes=sorted({n for t in inter for n in t})
    areas=[sum(np.linalg.norm(area_vec(X0[list(t)])) for t,g in zip(tris,tags) if g==k+1)*1e-6 for k in range(len(io))]
    qf=dict(q,bcs=[B[n] for n in io],mats=[mats[fl[0]]],turb=False,fsi2=False,steps=1,remesh=False)
    qs=dict(q,bcs=[B[n] for n in sb],mats=[mats[i] for i in so],steps=1,engine='ccx')
    Ms={'pos':M['pos'],'tets':[M['tets'][i] for i in so],'faces':[M['faces'][n] for n in sb]}
    mu=float(mats[fl[0]].get('mu',0.001))
    d=np.zeros_like(X0); om=0.5; hist=[]; best=None; conv=False; res=0
    hf=float(q['h']); gmin=0.3*hf                  # room kept in the fluid mesh
    gs=min(float(q.get('gap') or 0.1),gmin)            # gap at which the solids really stop
    fp=[]; fb=[]                                       # contact pairs of the last solid solve
    fwalls=[]
    for k,(_,opp) in bfaces(TFl).items():
        fwalls+=[(t[:3],opp) for t in fs[k] if k not in ss]
    bodies=[]; Fs={i:bfaces(M['tets'][i]) for i in so}
    for i in so:      # outer faces of every solid; faces bonded to another solid are left out
        S=split4(M['tets'][i])
        bodies.append([(t[:3],Fs[i][k][1]) for k in Fs[i] if not any(k in Fs[j] for j in so if j!=i) for t in S[k]])
    faces_s=[t[:3] for t in inter]
    clamped={int(n) for k,b in enumerate(qs['bcs']) if b['type']=='fix' for t in Ms['faces'][k] for n in t}
    kc=10*max(float(mats[i]['E']) for i in so)*hf
    nel=sum(len(M['tets'][i]) for i in so); touching=0; cpts=[]
    # obstacles for gap sealing (on the current fluid surface): fixed walls, and each group of bonded solids
    group={i:i for i in so}
    for i in so:
        for j in so:
            if i<j and set(Fs[i])&set(Fs[j]):
                old=group[j]; group={k:(group[i] if g==old else g) for k,g in group.items()}
    members={i:{int(v) for v in M['tets'][i].ravel()} for i in so}
    parts={}
    for t in inter:
        i=next(i for i in so if all(int(v) in members[i] for v in t))
        parts.setdefault(group[i],[]).append([int(v) for v in t])
    surfaces=[np.array([[int(v) for v in t[:3]] for t,_ in fwalls])]+[np.array(p) for p in parts.values()]
    reach=float(np.linalg.norm(np.ptp(X0[inodes],axis=0)))+4*hf
    good=d; goodp=(fp,fb); lin=None; cuts=0; it=0; tm={'walls':0,'mesh':0,'flow':0,'solid':0}; its=0
    while it<40:
        t0=time.time(); X=morph_walls(X0,tris,inter,open_gap(X0,d,fp,fb,gs,gmin)); tm['walls']+=time.time()-t0
        try:
            tr,tg=tris,tags
            if folded(X0,X,tris):
                tr,tg,left=repair_walls(X0,X,tris,tags,inter)
                assert not left,f'the wall mesh folds over ({left} left after repair): '+fold_info(X0,X,tris,inter,d,good,fp,fb)
                log.append(f'wall mesh repaired: {len(tris)-len(tr)} triangles removed')
            P,T,f,st=flow_solve(qf,X,tr,tg,areas,(cpts,surfaces,gmin) if cpts else None)
        except subprocess.TimeoutExpired: raise
        except Exception as e:
            # the step was too large for the mesh: go half way back to the last shape that worked
            try: gmsh.finalize()
            except Exception: pass
            assert it and cuts<6,f'the fluid mesh cannot follow the deformation (the solid probably touches a wall or closes the passage): {e}'
            # the newest contact pairs also reshape the fluid mesh (open_gap): go back to those of the last good shape,
            # otherwise every half step repeats the same fold
            fp,fb=goodp
            cuts+=1; lin=None; d=good+0.5*(d-good); om*=0.5; del hist[:]; log.append(f'FSI step cut {cuts}: {e}'); continue
        good=d; goodp=(fp,fb); cuts=0; it+=1
        tm['mesh']+=st.pop('t_mesh'); tm['flow']+=st.pop('t_flow'); its+=st.pop('its'); t0=time.time()
        tree=cKDTree(P); wid=tree.query(X[np.array(inter)]*0.001)[1]
        F=traction(P,T,f['velocity'],f['pressure'],mu,[tuple(int(v) for v in r) for r in wid])
        load={}
        for t,v in zip(inter,F):
            for n in t: load[n]=load.get(n,0)+v/3
        inp=ccx_inp(qs,Ms,load).replace('*STEP, INC=1000','*STEP, NLGEOM, INC=1000').replace('*STATIC\n','*STATIC\n0.2,1.0\n')
        open('solid.inp','w').write(inp)
        log_=run(['ccx','-i','solid']); assert '*ERROR' not in log_,'CalculiX error: '+log_[log_.index('*ERROR'):][:600]
        frd=read_frd(open('solid.frd').read()); U=frd['DISP'][-1]
        new=np.zeros_like(X0)
        for n,v in U.items():
            if n<len(X0): new[n]=v[:3]
        # contact pairs are re-linearised about the current accepted shape (handles sliding and moving partners)
        Xc=X0+d
        pairs=wall_pairs(X0,Xc,fwalls,faces_s,inodes,gmin,reach,gs)
        # solid-solid pairs are linearised about the last solid solution (which already satisfies contact), not about
        # the extrapolated shape d: d may cross the other solid, and crossed nodes would lose their pair
        Xb=X0+(d if lin is None else lin)
        bp=body_pairs(X0,Xb,bodies,gs,reach) if len(bodies)>1 else []
        unit=lambda x:x/max(np.linalg.norm(x),1e-30)
        def sep(u,v,t,w):   # gap along the direction of the current accepted shape (negative = crossed)
            return float((X0[v]+u[v]-w@(X0[t]+u[t]))@unit(Xb[v]-w@Xb[t]))
        pairs=[x for x in pairs if x[0] not in clamped]; bp=[x for x in bp if x[0] not in clamped]
        violated=any(-(new[v]@n)>c for v,n,c in pairs) or any(sep(new,v,t,w)<min(gs,g0) for v,t,w,g0 in bp)
        touching=0; cpts=[]; springs=None; fp=pairs; fb=bp; diag=f'no contact, Umax={np.linalg.norm(new,axis=1).max():.4g}'
        if violated:
            free=np.linalg.norm(new,axis=1).max()
            mv=np.linalg.norm(new,axis=1)
            use=[(v,n,c) for v,n,c in pairs if c<1.5*mv[v]+2*gmin]
            buse=[(v,t,w,nn,allowed(float((X0[v]-w@X0[t])@nn),gs)) for v,t,w,g0 in bp for nn in [unit(Xb[v]-w@Xb[t])] if g0<1.5*(mv[v]+mv[t].max())+2*gmin]
            # a stiff one-sided spring can make Newton diverge: try again with softer springs
            # (penetration is still checked below)
            # two-way pairs can over-constrain Newton: fall back to the usual one-way (slave -> master) contact
            first={int(n) for t,_ in bodies[0] for n in t} if bodies else set()
            tries=[('two-way',1,buse)]
            if buse:
                tries+=[('one-way A->B',1,[x for x in buse if x[0] in first]),('one-way B->A',1,[x for x in buse if x[0] not in first])]
            tries+=[('two-way soft',0.1,buse)]
            failed=[]
            for name,soft,sub in tries:
                open('solid.inp','w').write(add_contact(inp,use,sub,X0,len(X0),nel+1,kc*soft))
                try:
                    log_=run(['ccx','-i','solid'])
                    if '*ERROR' not in log_: break
                except AssertionError: pass
                failed.append(f'{name} ({len(sub)} solid springs)'); log.append(f'contact solve failed: {name}\n')
            else:
                raise AssertionError(f'ccx failed for every contact form: {failed}; wall springs={len(use)}, k={kc:.3g}, '
                                     f'Umax without contact={free:.3g}')
            solved=f'{name}, failed before: {failed}'
            springs=(use,sub,kc*soft)
            frd=read_frd(open('solid.frd').read()); U=frd['DISP'][-1]
            for n,v in U.items():
                if n<len(X0): new[n]=v[:3]
            hit={v for v,n,c in use if -(new[v]@n)>max(0.98*c,0.05*gmin)}
            hit|={v for v,t,w,nn,c in buse if sep(new,v,t,w)<min(1.02*gs+0.05,float((X0[v]-w@X0[t])@nn)-0.05*gs)}
            touching=len(hit); cpts=[X0[v]+new[v] for v in sorted(hit)]
            rd=lambda a:np.round(a,2).tolist()
            where=[f'wall at {rd(X0[v])} n={rd(n)} allowed={c:.2g}' for v,n,c in use if v in hit]+[f'solid at {rd(X0[v])}' for v,t,w,nn,c in buse if v in hit]
            gaps=[sep(new,v,t,w) for v,t,w,g0 in bp]
            diag=f'contact solved {solved}; smallest solid gap={min(gaps,default=9):.3g} mm; Umax without contact={free:.4g}; '+'; '.join(where[:8])
            assert all(-(new[v]@n)<c+0.6*gmin for v,n,c in use),'wall contact failed: the solid goes through a wall'
        tm['solid']+=time.time()-t0
        step=0. if lin is None else float(np.abs(new-lin)[inodes].max()); lin=new.copy()
        r=(new-d)[inodes]; res=np.abs(r).max()/max(np.abs(new).max(),1e-3*float(q['h']))
        log.append(f"FSI iteration {it}: residual {res:.2e}, contact {touching}, sealed {st['sealed']}, solid change {step:.2g} mm"); print(log[-1],time.strftime('%H:%M:%S'),flush=True)
        if res<5e-3: conv=True; break
        if best and res>3*best[0]:
            om=max(0.05,0.6*om); del hist[:]; d=best[1]+om*(best[2]-best[1])
        else:
            if not best or res<best[0]: best=(res,d.copy(),new.copy())
            d=iqn_step(hist,d,new,inodes,om)
    # one result: deformed solid (corner nodes) + the last fluid mesh
    sn=sorted({int(v) for row in TSo for v in row[:4]}); ix={n:i for i,n in enumerate(sn)}
    Ts=[[ix[int(v)] for v in row[:4]] for row in TSo]; ns=len(sn); nf=len(P)
    tets=np.array(Ts+(T+ns).tolist())
    pts=np.concatenate([(X0+d)[sn],P*1000])
    S=frd['STRESS'][-1]
    vm=lambda s:float(np.sqrt(0.5*((s[0]-s[1])**2+(s[1]-s[2])**2+(s[2]-s[0])**2)+3*(s[3]**2+s[4]**2+s[5]**2)))
    rnd=lambda a:[float(f'{v:.5g}') for v in a]
    cp={}
    if springs:
        outer=[t for i in so for k,sub_ in split4(M['tets'][i]).items() if not any(k in Fs[j] for j in so if j!=i) for t in sub_]
        total,mean,cp=contact_pressure(*springs,new,outer,X0+new)
        if cp: st.update(cforce=total,cpmean=mean,cpmax=max(cp.values()),pfmax=float(f['pressure'].max())*1e-6)
    fr={'CP':rnd([cp.get(n,0) for n in sn]+[0]*nf),'U':rnd([np.linalg.norm(d[n]) for n in sn]+[0]*nf),'S':rnd([vm(S[n]) for n in sn]+[0]*nf),
        'W':rnd([0]*ns+np.linalg.norm(f['velocity'],axis=1).tolist()),'Pa':rnd([0]*ns+f['pressure'].tolist())}
    st.update(ne=len(tets),nn=len(pts),qmin=M['qmin'],remesh=it)
    pin_re(qf,areas,f['velocity'],st)
    st['timing']=' '.join(f'{k}={v:.0f}s' for k,v in tm.items())+f" | fluid nodes={st.pop('nodes')}, flow iterations={its}"
    last=' / '.join([l.split(': ',1)[1] for l in log if l.startswith('FSI iteration')][-6:])
    warn=[] if conv else [f'FSI coupling not converged after {it} iterations (residual {res:.1e}); history: {last}; refine the mesh or lower the inlet speed/pressure']
    st['contact']=touching; st['diag']=diag
    st['sealed']=st.get('sealed',0)
    if touching: warn.append(f'contact at {touching} nodes; solids stop at {gs:.2g} mm, the fluid mesh keeps {gmin:.2g} mm there'+(f' and sealed with a porous layer ({st["sealed"]} elements)' if st['sealed'] else ', but NOT sealed: fluid can pass through it'))
    if touching and 'inlet' in kinds: warn.append('contact with a fixed inlet speed: if the path closes, the pressure grows without bound; for sealing use the pressure inlet')
    if st.get('re',0)>2300: warn.append(f"Re={st['re']:.3g} is turbulent but this mode is laminar")
    faces=[v for tri,_ in bfaces(tets).values() for v in tri]
    return {'p':pts.round(5).ravel().tolist(),'t':tets.ravel().tolist(),'f':faces,'frames':[fr],'times':[0],'stats':st,'warn':warn}

# ---- one-click self test: builds its own models, runs each feature, returns a text report ----
def brep(build):
    gmsh.initialize(); build(gmsh.model.occ); gmsh.model.occ.synchronize(); gmsh.write('t.brep'); gmsh.finalize()
    return open('t.brep').read()

def pts(c,u,v):
    # sample points inside a face: centre c and small offsets along u, v
    return [c[i]+a*u[i]+b*v[i] for a,b in ((0,0),(1,0),(-1,0),(0,1),(0,-1)) for i in range(3)]

def tmat(**kw):
    return dict(dict(E=210000,nu=0.3,rho=7850,k=45,sig=0,alpha=1.2e-5,mu=0.001,cp=460,c=343,mur=1,NI=0,Br=0,cax=2,mdir=4,epsr=1,tand=0,fl=0),**kw)

def tjob(breps,mats,bcs=(),**kw):
    return dict(dict(engine='elmer',breps=breps,mats=mats,bcs=list(bcs),h=4,Tref=20,steps=1,dur=1,air=1.5,freq=0,emf=0,turb=False,fsi2=False,wd=0,remesh=False),**kw)

def t_wave():
    box=brep(lambda o:o.addBox(0,0,0,22.86,10.16,50))
    face=lambda z:[pts((11.43,5.08,z),(4,0,0),(0,2,0))]
    r=solve(tjob([box],[tmat()],[{'type':'eport','v':[1],'faces':face(0)},{'type':'eabs','v':[1],'faces':face(50)}],emf=1e10,h=2.4))
    s=r['stats']['sp']; v=[float(x) for x in re.findall(r'= ([\d.]+)',s)]
    return v[0]<0.08 and abs(v[1]-1)<0.08, s+f" | Emax={max(r['frames'][0]['E']):.3f}"

def coil_parts():
    coil=brep(lambda o:o.cut([(3,o.addCylinder(0,0,-10,0,0,20,18))],[(3,o.addCylinder(0,0,-10,0,0,20,12))]))
    core=brep(lambda o:o.addCylinder(0,0,-20,0,0,40,8))
    return [coil,core]

def core_max(r,key):
    P=np.reshape(r['p'],(-1,3)); m=(np.hypot(P[:,0],P[:,1])<6)&(abs(P[:,2])<10)
    return float(np.array(r['frames'][0][key])[m].max())

def t_sat():
    br=coil_parts(); bh=[[0,0],[200,.7],[500,1.15],[1000,1.35],[2000,1.5],[5000,1.65],[10000,1.75],[50000,2.1]]
    res=[solve(tjob(br,[tmat(NI=20000),tmat(mur=1000,**x)],h=3)) for x in ({},{'bh':bh})]
    a,b=(core_max(r,'B') for r in res)
    return b<0.9*a and not any('saturation' in w for w in res[1]['warn']), f'core B: linear {a:.0f} mT, B-H {b:.0f} mT; {res[1]["warn"]}'

def t_eddy():
    face=lambda z:pts((0,0,z),(4,0,0),(0,4,0))
    r=solve(tjob(coil_parts(),[tmat(NI=500),tmat(rho=2700,k=200,cp=900,sig=3e7)],[{'type':'conv','v':[10,20],'faces':[face(-20),face(20)]}],emf=50,h=3))
    j,t=core_max(r,'J'),core_max(r,'T')
    return j>0 and 20<t<2000, f"J={j:.3g} A/mm2, T={t:.4g} C, Qmax={max(r['frames'][0].get('Q',[0])):.3g} W/m3"

def t_fsi():
    flap=lambda o:o.addBox(48,0,0,4,12,10)
    fluid=brep(lambda o:o.cut([(3,o.addBox(0,0,0,100,20,10))],[(3,flap(o))]))
    bcs=[{'type':'inlet','v':[0.02],'faces':[pts((0,10,5),(0,5,0),(0,0,3))]},{'type':'outlet','v':[0],'faces':[pts((100,10,5),(0,5,0),(0,0,3))]},
         {'type':'fix','v':[],'faces':[pts((50,0,5),(1,0,0),(0,0,3))]}]
    r=solve(tjob([fluid,brep(flap)],[tmat(fl=1,rho=1000),tmat(E=0.5,rho=1100)],bcs,h=2.5,fsi2=True,remesh=True))
    u=max(r['frames'][0]['U'])
    return 0<u<10 and not any('converged' in w for w in r['warn']), f"Umax={u:.4g} mm, iterations={r['stats']['remesh']}; {r['warn']} [{r['stats']['timing']}]"

def t_fsi_large():
    flap=lambda o:o.addBox(48,0,0,4,12,10)
    fluid=brep(lambda o:o.cut([(3,o.addBox(0,0,0,100,20,10))],[(3,flap(o))]))
    bcs=[{'type':'inlet','v':[0.02],'faces':[pts((0,10,5),(0,5,0),(0,0,3))]},{'type':'outlet','v':[0],'faces':[pts((100,10,5),(0,5,0),(0,0,3))]},
         {'type':'fix','v':[],'faces':[pts((50,0,5),(1,0,0),(0,0,3))]},{'type':'force','v':[0.5,0,0],'faces':[pts((48,6,5),(0,3,0),(0,0,3))]}]
    r=solve(tjob([fluid,brep(flap)],[tmat(fl=1,rho=1000),tmat(E=0.5,rho=1100)],bcs,h=4,fsi2=True,remesh=True))
    u=max(r['frames'][0]['U'])
    return 1.5<u<9 and not any('converged' in w for w in r['warn']), f"Umax={u:.4g} mm (element 4 mm), iterations={r['stats']['remesh']}; {r['warn']} [{r['stats']['timing']}] DIAG: {r['stats']['diag']}"

def t_fsi_contact():
    flap=lambda o:o.addBox(48,0,0,4,12,10)
    def channel(o):
        a=o.addBox(0,0,0,100,20,10); o.cut([(3,a)],[(3,flap(o)),(3,o.addBox(55,8,0,5,12,10))])
    bcs=[{'type':'inlet','v':[0.02],'faces':[pts((0,10,5),(0,5,0),(0,0,3))]},{'type':'outlet','v':[0],'faces':[pts((100,10,5),(0,5,0),(0,0,3))]},
         {'type':'fix','v':[],'faces':[pts((50,0,5),(1,0,0),(0,0,3))]},{'type':'force','v':[0.5,0,0],'faces':[pts((48,6,5),(0,3,0),(0,0,3))]}]
    r=solve(tjob([brep(channel),brep(flap)],[tmat(fl=1,rho=1000),tmat(E=0.5,rho=1100)],bcs,h=4,fsi2=True,remesh=True))
    u=max(r['frames'][0]['U']); n=r['stats']['contact']
    return n>0 and r['stats']['sealed']>0 and 1.2<u<3.8 and not any('converged' in w for w in r['warn']), f"Umax={u:.4g} mm (wall at 3 mm), contact nodes={n}, sealed elements={r['stats']['sealed']}, iterations={r['stats']['remesh']}; {r['warn']} [{r['stats']['timing']}]"

def t_fsi_bodies():
    f1=lambda o:o.addBox(40,0,0,4,12,10); f2=lambda o:o.addBox(47,0,0,4,12,10)
    fluid=brep(lambda o:o.cut([(3,o.addBox(0,0,0,100,20,10))],[(3,f1(o)),(3,f2(o))]))
    bcs=[{'type':'inlet','v':[0.02],'faces':[pts((0,10,5),(0,5,0),(0,0,3))]},{'type':'outlet','v':[0],'faces':[pts((100,10,5),(0,5,0),(0,0,3))]},
         {'type':'fix','v':[],'faces':[pts((42,0,5),(1,0,0),(0,0,3))]},{'type':'fix','v':[],'faces':[pts((49,0,5),(1,0,0),(0,0,3))]},
         {'type':'force','v':[0.9,0,0],'faces':[pts((40,6,5),(0,3,0),(0,0,3))]}]
    r=solve(tjob([fluid,brep(f1),brep(f2)],[tmat(fl=1,rho=1000),tmat(E=0.5,rho=1100),tmat(E=0.5,rho=1100)],bcs,h=4,fsi2=True,remesh=True))
    n=r['stats']['contact']
    return n>0 and not any('converged' in w for w in r['warn']), f"contact nodes={n}, Umax={max(r['frames'][0]['U']):.4g} mm, iterations={r['stats']['remesh']}; {r['warn']} [{r['stats']['timing']}] DIAG: {r['stats']['diag']}"

def ref_case(F,h,wall,gap=0):
    flap=lambda o:o.addBox(48,0,0,4,12,10)
    def channel(o):
        a=o.addBox(0,0,0,100,20,10); o.cut([(3,a)],[(3,flap(o))]+([(3,o.addBox(55,8,0,5,12,10))] if wall else []))
    bcs=[{'type':'inlet','v':[0.001],'faces':[pts((0,10,5),(0,5,0),(0,0,3))]},{'type':'outlet','v':[0],'faces':[pts((100,10,5),(0,5,0),(0,0,3))]},
         {'type':'fix','v':[],'faces':[pts((50,0,5),(1,0,0),(0,0,3))]},{'type':'force','v':[F,0,0],'faces':[pts((48,6,5),(0,3,0),(0,0,3))]}]
    r=solve(tjob([brep(channel),brep(flap)],[tmat(fl=1,rho=1000),tmat(E=0.5,rho=1100)],bcs,h=h,fsi2=True,remesh=True,gap=gap))
    assert not any('converged' in w for w in r['warn']),f'not converged: {r["warn"]}'
    return r

def t_ref_gap():
    # the flap (face at x=52) must stop 1.2 mm before the obstacle face at x=55
    r=ref_case(0.5,4,True); P=np.array(r['p']).reshape(-1,3); U=np.array(r['frames'][0]['U'])
    gap=55-float(P[(U>0)&(P[:,1]>=8)&(P[:,0]<57),0].max())
    return -0.05<=gap<=0.25, f"contact gap={gap:.3f} mm (reference 0.1, allowed -0.05..0.25), Umax={U.max():.4g} mm, iterations={r['stats']['remesh']} [{r['stats']['timing']}]"

def t_ref_beam():
    # cantilever with a uniform load, tip = F L^3/(8 E I); a short thick beam, so only approximate
    F=0.05; theory=F*12**3/(8*0.5*(10*4**3/12))
    r=ref_case(F,4,False); u=max(r['frames'][0]['U'])
    return 0.85<=u/theory<=1.35, f"small deflection={u:.4g} mm, beam theory={theory:.4g}, ratio={u/theory:.2f} (allowed 0.85..1.35) [{r['stats']['timing']}]"

def t_ref_mesh():
    # large deflection must not change much with a finer mesh
    a=max(ref_case(0.5,4,False)['frames'][0]['U']); r=ref_case(0.5,3,False); b=max(r['frames'][0]['U'])
    return abs(a-b)/b<=0.07, f"large deflection h=4: {a:.4g}, h=3: {b:.4g}, difference={abs(a-b)/b*100:.1f}% (allowed 7%) [{r['stats']['timing']}]"

def t_pressure_inlet():
    box=brep(lambda o:o.addBox(0,0,0,100,20,10))
    bcs=[{'type':'pinlet','v':[0.2],'faces':[pts((0,10,5),(0,5,0),(0,0,3))]},{'type':'outlet','v':[0],'faces':[pts((100,10,5),(0,5,0),(0,0,3))]}]
    r=solve(tjob([box],[tmat(fl=1,rho=1000)],bcs,h=3))
    p=r['frames'][0]['Pa']; w=max(r['frames'][0]['W'])
    return 0.18<=max(p)<=0.22 and min(p)>-0.02 and w>0.001, f'p={min(p):.4g}..{max(p):.4g} Pa (inlet 0.2), Vmax={w:.4g} m/s'

def t_pressure_contact():
    flap=lambda o:o.addBox(48,0,0,4,12,10)
    def channel(o):
        a=o.addBox(0,0,0,100,20,10); o.cut([(3,a)],[(3,flap(o)),(3,o.addBox(55,8,0,5,12,10))])
    bcs=[{'type':'pinlet','v':[1],'faces':[pts((0,10,5),(0,5,0),(0,0,3))]},{'type':'outlet','v':[0],'faces':[pts((100,10,5),(0,5,0),(0,0,3))]},
         {'type':'fix','v':[],'faces':[pts((50,0,5),(1,0,0),(0,0,3))]},{'type':'force','v':[0.5,0,0],'faces':[pts((48,6,5),(0,3,0),(0,0,3))]}]
    r=solve(tjob([brep(channel),brep(flap)],[tmat(fl=1,rho=1000),tmat(E=0.5,rho=1100)],bcs,h=4,fsi2=True,remesh=True))
    p=max(r['frames'][0]['Pa']); n=r['stats']['contact']
    return n>0 and r['stats']['sealed']>0 and 0.8<p<1.2 and r['stats'].get('cpmax',0)>0 and not any('converged' in w for w in r['warn']), f"contact force={r['stats'].get('cforce',0):.3g} N, pressure mean={r['stats'].get('cpmean',0):.3g} max={r['stats'].get('cpmax',0):.3g} MPa; Pmax={p:.4g} Pa (inlet 1), contact nodes={n}, sealed={r['stats']['sealed']}; {r['warn']}"

def t_hertz():
    # half cylinder pressed on a block: peak pressure against Hertz line contact p0=sqrt(F E*/(pi R L)), plane stress
    R,L,E,nu=10,2,10,0.3
    def half(o): o.cut([(3,o.addCylinder(0,R,0,0,0,L,R))],[(3,o.addBox(-R,R,0,2*R,R,L))])
    block=brep(lambda o:o.addBox(-10,-5,0,20,5,L))
    bcs=[{'type':'disp','v':[0,-0.3,0],'faces':[pts((0,R,L/2),(4,0,0),(0,0,.5))]},{'type':'fix','v':[],'faces':[pts((0,-5,L/2),(4,0,0),(0,0,.5))]}]
    r=solve(tjob([brep(half),block],[tmat(E=E,nu=nu),tmat(E=E,nu=nu)],bcs,engine='ccx',contact=True,h=0.6))
    s=r['stats']; F=s['cforce']; p0=(F*E/2/(np.pi*R*L))**0.5
    ratio=s['cpmax']/p0 if p0 else 0
    return 0.8<=ratio<=1.25, f"force={F:.4g} N, peak pressure={s['cpmax']:.4g} MPa, Hertz={p0:.4g}, ratio={ratio:.2f} (allowed 0.8..1.25)"

def t_rubber():
    # tension bar against the incompressible solution P=2(l-1/l^2)(C10+C01/l); the clamped end stiffens it a little
    out=[]; ok=True
    for c10,c01 in ((0.5,0),(0.4,0.1)):
        l=1.3; F=2*(l-l**-2)*(c10+c01/l)*25
        bcs=[{'type':'fix','v':[],'faces':[pts((2.5,2.5,0),(1,0,0),(0,1,0))]},{'type':'force','v':[0,0,F],'faces':[pts((2.5,2.5,40),(1,0,0),(0,1,0))]}]
        r=solve(tjob([brep(lambda o:o.addBox(0,0,0,5,5,40))],[tmat(c10=c10,c01=c01,nu=0.49)],bcs,engine='ccx',h=2.5))
        u=max(r['frames'][0]['U']); ratio=u/((l-1)*40); ok&=0.9<=ratio<=1.07
        out.append(f'C10={c10} C01={c01}: elongation={u:.4g} mm (theory 12), ratio={ratio:.2f}')
    return ok,'; '.join(out)+' (allowed 0.90..1.07)'

def t_load_steps():
    # two stacked blocks: assembly force = E A d/H; side pressure on the upper block in step 2 must raise it (Poisson)
    low=brep(lambda o:o.addBox(-5,0,-5,10,5,10)); up=brep(lambda o:o.addBox(-5,5,-5,10,5,10))
    base=[{'type':'disp','v':[0,-0.1,0],'faces':[pts((0,10,0),(2,0,0),(0,0,2))]},{'type':'fix','v':[],'faces':[pts((0,0,0),(2,0,0),(0,0,2))]}]
    side=[{'type':'press','v':[0.5],'faces':[pts((x,7.5,0),(0,1,0),(0,0,2)) for x in (-5,5)]+[pts((0,7.5,z),(2,0,0),(0,1,0)) for z in (-5,5)]}]
    F=[solve(tjob([up,low],[tmat(E=10),tmat(E=10)],base+x,engine='ccx',contact=True,h=2.5))['stats']['cforce'] for x in ([],side)]
    return 9<=F[0]<=12 and F[1]>1.2*F[0], f"contact force: assembly {F[0]:.4g} N (theory about 10), with pressure {F[1]:.4g} N (must rise at least 20%, upper bound about 25)"

def t_seal():
    # a ring squeezed on a plate must block the way from its inside to its outside; a lifted ring must not
    ring=brep(lambda o:o.cut([(3,o.addCylinder(0,0,0,0,4,0,10))],[(3,o.addCylinder(0,0,0,0,4,0,6))]))
    plate=brep(lambda o:o.addBox(-12,-3,-12,24,3,24))
    got=[]
    for dy in (-0.2,0.1):
        bcs=[{'type':'disp','v':[0,dy,0],'faces':[pts((8,4,0),(1,0,0),(0,0,1))]},{'type':'fix','v':[],'faces':[pts((0,-3,0),(3,0,0),(0,0,3))]},
             {'type':'press','v':[0.05],'faces':[pts((6,2,0),(0,1,0),(0,0,1))]},{'type':'dry','v':[],'faces':[pts((10,2,0),(0,1,0),(0,0,1))]}]
        r=solve(tjob([ring,plate],[tmat(E=5),tmat()],bcs,engine='ccx',contact=True,h=2))
        got.append((r['stats']['seal'],r['stats']['cpmax']))
    return [g[0] for g in got]==['closed','open'], f'squeezed: {got[0][0]} (max contact {got[0][1]:.3g} MPa, fluid 0.05), lifted: {got[1][0]}'

def t_oring():
    # AS568-010 O-ring (ID 6.071, section 1.778 mm), FKM 72 Shore A, between two flat plates.
    # Pass/fail: Lindley's empirical load formula with E from Gent's hardness relation (same E as the model).
    # The Apple Rubber chart values (read by eye from a figure, friction not reported) are only reported.
    ID,d,S=6.071,1.778,72
    E=0.0981*(56+7.62336*S)/(0.137505*(254-2.54*S)); D=ID+d
    ring=brep(lambda o:o.addTorus(0,0,0,D/2,d/2))
    plate=lambda z:brep(lambda o:o.cut([(3,o.addCylinder(0,0,z,0,0,0.8,5.8))],[(3,o.addCylinder(0,0,z,0,0,0.8,2.0))]))
    low,top=plate(-d/2-0.8),plate(d/2)
    ok=True; got=[]
    for eps,chart in ((0.10,4.5),(0.20,11)):
        bcs=[{'type':'fix','v':[],'faces':[pts((D/2,0,-d/2-0.8),(0.5,0,0),(0,0.5,0))]},{'type':'disp','v':[0,0,-eps*d],'faces':[pts((D/2,0,d/2+0.8),(0.5,0,0),(0,0.5,0))]}]
        r=solve(tjob([ring,low,top],[tmat(c10=E/6,nu=0.49),tmat(),tmat()],bcs,engine='ccx',contact=True,mu_c=0.1,h=0.4))
        F=r['stats']['cforce']/2   # the total counts the lower and the upper contact
        lindley=np.pi*D*d*E*(1.25*eps**1.5+50*eps**6); test=chart*(np.pi*D/25.4)*4.448222
        ok&=0.7<=F/lindley<=1.4
        got.append(f'squeeze {eps*100:.0f}%: F={F:.3g} N, Lindley={lindley:.3g} (ratio {F/lindley:.2f}), Apple chart={test:.3g} (ratio {F/test:.2f}), peak pressure={r["stats"]["cpmax"]:.3g} MPa')
    return ok,'; '.join(got)+' (pass: Lindley ratio 0.7..1.4)'

def paper_oring(squeeze,ref):
    # Shoyama & Fujimoto, Mech. Eng. J. 5(2), 2018, DOI 10.1299/mej.17-00444: JIS G35 NBR-70 ring, Mooney-Rivlin
    # C10=0.43 C01=0.41 MPa, frictionless. Reference: hydrostatic pressure at the section centre (their Table 4, ABAQUS).
    # Differences: flat plates instead of the cylindrical groove, no installation stretch, nu 0.49 instead of 0.498
    ID,d=34.4,3.1; R=(ID+d)/2
    ring=brep(lambda o:o.addTorus(0,0,0,R,d/2))
    plate=lambda z:brep(lambda o:o.cut([(3,o.addCylinder(0,0,z,0,0,0.9,R+2.5))],[(3,o.addCylinder(0,0,z,0,0,0.9,R-2.5))]))
    bcs=[{'type':'fix','v':[],'faces':[pts((R,0,-d/2-0.9),(1,0,0),(0,1,0))]},{'type':'disp','v':[0,0,-squeeze*d],'faces':[pts((R,0,d/2+0.9),(1,0,0),(0,1,0))]}]
    r=solve(tjob([ring,plate(-d/2-0.9),plate(d/2)],[tmat(c10=0.43,c01=0.41,nu=0.49),tmat(),tmat()],bcs,engine='ccx',contact=True,h=0.75))
    P=np.reshape(r['p'],(-1,3)); centre=np.hypot(np.hypot(P[:,0],P[:,1])-R,P[:,2]+squeeze*d/2)<0.4
    assert centre.any(),'no node at the section centre'
    p=float(np.array(r['frames'][0]['Ph'])[centre].mean())
    return 0.75<=p/ref<=1.25, f"squeeze {squeeze*100:.0f}%: centre hydrostatic pressure={p:.3g} MPa, paper={ref} (ratio {p/ref:.2f}, allowed 0.75..1.25), total contact force both sides={r['stats']['cforce']:.4g} N"

def t_paper15(): return paper_oring(0.15,0.26)
def t_paper20(): return paper_oring(0.20,0.42)
def t_paper25(): return paper_oring(0.25,0.62)

TESTS=(('paper o-ring 15%',t_paper15),('paper o-ring 20%',t_paper20),('paper o-ring 25%',t_paper25),('o-ring compression',t_oring),('seal line',t_seal),('load steps',t_load_steps),('rubber tension',t_rubber),('hertz contact',t_hertz),('pressure inlet channel',t_pressure_inlet),('pressure inlet sealing',t_pressure_contact),('accuracy contact gap',t_ref_gap),('accuracy beam theory',t_ref_beam),('accuracy mesh refinement',t_ref_mesh),('two solids contact',t_fsi_bodies),('wall contact FSI',t_fsi_contact),('large deformation FSI',t_fsi_large),('waveguide S-parameters',t_wave),('iron saturation',t_sat),('eddy current + heat',t_eddy),('FSI remeshing',t_fsi))

# tests that already passed are not repeated (empty this set to run everything again)
PASSED={n for n,_ in TESTS if 'o-ring' not in n}   # temporary: set() before release

def one_test(name):
    global DEADLINE
    DEADLINE=time.time()+1200   # no test may hang: 20 minutes at most
    fn=dict(TESTS)[name]; del log[:]; os.chdir(tempfile.mkdtemp()); t0=time.time(); print('TEST',name,time.strftime('%H:%M:%S'),flush=True)
    try: ok,info=fn(); line=f"{'PASS' if ok else 'CHECK'} {name} ({time.time()-t0:.0f}s): {info}"
    except Exception as e:
        try: gmsh.finalize()
        except Exception: pass
        text='\n'.join(log); err=[l for l in text.splitlines() if re.search('error',l,re.I)][-6:]
        line=f"FAIL {name} ({time.time()-t0:.0f}s): {type(e).__name__}: {e}\n"+'\n'.join(err)+'\n--- log tail ---\n'+text[-900:]
    print(line,flush=True)
    return line

def selftest():
    # each test in its own process, side by side on the runner's cores
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    names=[n for n,_ in TESTS if n not in PASSED]; rep=[]
    with ProcessPoolExecutor(max(1,min(len(names),os.cpu_count() or 1)),mp_context=get_context('fork')) as pool:
        for name,job_ in [(n,pool.submit(one_test,n)) for n in names]:
            try: rep.append(job_.result())
            except Exception as e: rep.append(f'FAIL {name}: the test process stopped: {type(e).__name__}: {e}')
    rep.append('SKIP (passed before): '+', '.join(n for n,_ in TESTS if n in PASSED))
    return {'report':'\n\n'.join(rep),'p':[],'f':[],'t':[],'frames':[{}],'times':[0],'stats':{},'warn':[]}

def solve(q):
    if q.get('selftest'): return selftest()
    q=dict(q,contact=bool(q.get('contact')) and q['engine']=='ccx')
    assert q['contact'] or not any(b['type']=='dry' for b in q['bcs']),'the seal check needs the contact option and the CalculiX button'
    assert q['engine']!='elmer' or not any(float(m.get('c10',0) or 0) for m in q['mats']),'rubber material runs with the CalculiX button only'
    assert q['engine']!='elmer' or not any(b['type']=='disp' for b in q['bcs']),'prescribed displacement runs with the CalculiX button only'
    V,F,st,keys,areas,M=mesh(q)
    out={'p':V.round(5).ravel().tolist(),'f':F.ravel().tolist(),'t':[],'frames':[{}],'times':[0],'stats':st,'warn':[]}
    if q['engine']=='elmer' and q.get('fsi2') and q.get('remesh'): return solve_fsi_remesh(q,dict(M,qmin=st['qmin']))
    if q['engine']=='ccx': ccx_solve(q,M,out)
    elif q['engine']=='elmer':
        if is_ac(q):  # at least 8 quadratic elements per wavelength
            need_h=min(float(m['c']) for m in q['mats'])/float(q['freq'])*1000/8
            if float(q['h'])>need_h*1.01:
                out['warn'].append(f'element size reduced to {need_h:.3g} mm for this frequency')
                V,F,st,keys,areas,M=mesh(dict(q,h=need_h))
                out.update(p=V.round(5).ravel().tolist(),f=F.ravel().tolist(),stats=st)
        if is_em(q):
            need_h=em_need_h(q)
            if float(q['h'])>need_h*1.01:
                out['warn'].append(f'element size reduced to {need_h:.3g} mm for this frequency')
                V,F,st,keys,areas,M=mesh(dict(q,h=need_h))
                out.update(p=V.round(5).ravel().tolist(),f=F.ravel().tolist(),stats=st)
        run(['ElmerGrid','14','2','p.msh','-out','p','-scale','0.001','0.001','0.001'])
        open('case.sif','w').write(sif(q,st['nn'],keys,areas,st,M['nif'],M.get('ports')))
        import glob
        sat=is_mag(q) and any(m.get('bh') for m in q['mats'])
        if sat:
            try: elog=run(['ElmerSolver','case.sif']); c=mag_change(elog)
            except AssertionError: c=None
            if c is None or c>1e-4:
                import glob
                for fn in glob.glob('**/case*.vtu',recursive=True): os.remove(fn)
                open('case.sif','w').write(sif_mag(q,keys,relax=0.3))
                elog=run(['ElmerSolver','case.sif']); c=mag_change(elog)
                if c is None or c>1e-4: out['warn'].append('saturation iterations not converged'+('' if c is None else f' (change {c:.1e})')+'; check the B-H curve or refine the mesh')
            st['bh']=1
        else: elog=run(['ElmerSolver','case.sif'])
        if q.get('turb') or q.get('fsi2'):
            bad=unconverged(elog,1e-3)
            if bad: out['warn'].append('not converged ('+', '.join(bad)+'); refine the mesh or lower the inlet speed')
        if any(b['type']=='pinlet' for b in q['bcs']):
            _,_,f=read_vtu(sorted(glob.glob('**/case*.vtu',recursive=True))[-1])
            assert 'velocity' in f,'the flow result has no velocity'
            pin_re(q,areas,f['velocity'],st)
            if st['re']>2300: out['warn'].append(f"Re={st['re']:.3g} is turbulent but the pressure inlet is laminar only")
        elif 're' in st:
            if st['re']>4000 and not q.get('turb'): out['warn'].append(f"Re={st['re']:.3g} is turbulent: enable the turbulence model")
            if st['re']<2300 and q.get('turb'): out['warn'].append(f"Re={st['re']:.3g} is laminar: the turbulence model should be off")
        import glob
        files=sorted(glob.glob('**/case*.vtu',recursive=True)); assert files,'no result file'
        frames=[]; harm=is_mag(q) and em_freq(q)>0
        if harm:
            st['harm']=1; out['warn']+=skin_warnings(q)
            if sat: out['warn'].append('saturation in a harmonic analysis is a first-harmonic approximation')
        wave=is_em(q)
        if wave: st['em']=1
        for fn in files:
            points,T,f=read_vtu(fn,EM_FIELDS if wave else HARM_FIELDS if harm else FIELDS)
            if not frames:
                used,inv=np.unique(T,return_inverse=True); P=points[used]*1000
                out['p']=P.round(5).ravel().tolist(); out['t']=inv.ravel().tolist()
                out['f']=cKDTree(P).query(V)[1][F].ravel().tolist()
            r={}
            if 'acoustic re' in f: f={'acoustic re':np.hypot(f['acoustic re'],f['acoustic im'])}
            if is_mag(q) and not harm: f={k:v for k,v in f.items() if k=='magnetic flux density'}
            for key,name,scale,nc in FIELDS:
                k=name if name in f else None
                if k:
                    x=np.linalg.norm(f[k],axis=1) if nc>1 else f[k]
                    r['Ac' if key=='Ar' else key]=[float(f'{v:.5g}') for v in x[used]*scale]
            if harm:
                # complex fields -> peak amplitude
                for key,name,scale,nc in HARM_FIELDS[0::2][:2]:
                    im=name[:-2]+'im'; assert name in f and im in f,f'the result file has no {name[:-3]}'
                    x=np.sqrt((f[name]**2).sum(1)+(f[im]**2).sum(1))
                    r[key[0]]=[float(f'{v:.5g}') for v in x[used]*scale]
                if q['bcs']:
                    assert 'temperature' in f,'the result file has no temperature'
                    t=f['temperature'][used]; r['T']=[float(f'{v:.5g}') for v in np.where(t==0,float(q['Tref']),t)]
                if 'joule heating' in f: r['Q']=[float(f'{v:.5g}') for v in f['joule heating'][used]]
            if wave:
                assert 'electric field re' in f and 'electric field im' in f,'the result file has no electric field'
                x=np.sqrt((f['electric field re']**2).sum(1)+(f['electric field im']**2).sum(1))
                r['E']=[float(f'{v:.5g}') for v in x[used]]
                text,power=sparams(q,M['ports'],points*1000,f['electric field re']+1j*f['electric field im'])
                if text:
                    st['sp']=text
                    if power>1.05: out['warn'].append(f'S-parameters give power {power:.2f} > 1: refine the mesh or move the ports away from discontinuities')
            assert r,'the result file has none of the expected fields'
            frames.append(r)
        out['frames']=frames
        dt=q['dur']/q['steps'] if q['steps']>1 else 0
        out['times']=[dt*(i+1) for i in range(len(frames))]
    return out

def main():
    global job,d
    job=os.environ['JOB']; assert re.fullmatch(r'[\w-]+',job)
    d=os.path.abspath('data/jobs/'+job); t0=time.time(); home=os.getcwd()
    try:
        blob=open(d+'/input.enc','rb').read()
        raw=kdf(blob[:16]).decrypt(blob[16:28],blob[28:],None)
        q=json.loads(gzip.decompress(raw) if raw[:2]==b'\x1f\x8b' else raw)
        os.chdir(tempfile.mkdtemp())
        out=solve(q)
        state={'state':'done','rc':0}; res={'mp':out,'dat':''}
    except Exception as e:
        traceback.print_exc()
        state={'state':'failed','rc':1,'error':f'{type(e).__name__}: {e}'}; res={'log':'\n'.join(log),'dat':''}
    os.chdir(home)
    state['secs']=round(time.time()-t0,1)
    salt,nonce=os.urandom(16),os.urandom(12)
    try: open(d+'/result.enc','wb').write(salt+nonce+kdf(salt).encrypt(nonce,gzip.compress(json.dumps(res).encode()),None))
    finally: json.dump(state,open(d+'/status.json','w'))

if __name__=='__main__': main()
