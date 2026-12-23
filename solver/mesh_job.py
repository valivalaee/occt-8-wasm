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
        elif len(flat)>1:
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
            io={n for n,b in enumerate(q['bcs']) if b['type'] in ('inlet','outlet')}
            for _,s in gmsh.model.getBoundary([(3,int(v)) for v in fl],combined=True,oriented=False):
                if not on[abs(s)]&io: on[abs(s)].add(len(q['bcs']))
        isfl={g:bool(q['mats'][i].get('fl')) for i in range(len(parts)) for g in gmsh.model.getEntitiesForPhysicalGroup(3,i+1)}
        nif=0
        for s in surf:
            up=[int(v) for v in gmsh.model.getAdjacencies(2,s)[0]]
            if len(up)==2 and sorted(isfl.get(v,False) for v in up)==[False,True]: on[s].add(len(q['bcs'])+1); nif+=1
        if mag:
            for _,s in gmsh.model.getBoundary([(3,int(v)) for v in air+[g for t in parts for d,g in t]],combined=True,oriented=False):
                on[abs(s)].add(len(q['bcs'])+2)
        keys=sorted({tuple(sorted(v)) for v in on.values() if v})
        for k,key in enumerate(keys): gmsh.model.addPhysicalGroup(2,[s for s in surf if tuple(sorted(on[s]))==key],k+1)
        rest=[s for s in surf if not on[s]]
        if rest: gmsh.model.addPhysicalGroup(2,rest,len(keys)+1)
        areas=[sum(occ.getMass(2,s) for s in f)*1e-6 for f in faces]
        h=float(q['h'])
        for k,v in {'Mesh.MeshSizeMax':h,'Mesh.MeshSizeMin':h/20,'Mesh.MeshSizeFromCurvature':20,
            'Mesh.Algorithm3D':alg,'Mesh.ElementOrder':1 if mag else 2,'Mesh.HighOrderOptimize':2,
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
    order=1 if is_mag(q) else 2
    tet,trt,nv,nt=(4,2,4,3) if order==1 else (11,9,10,6)
    tri=gmsh.model.mesh.getElementsByType(trt)[1].reshape(-1,nt)[:,:3]
    ids,inv=np.unique(tri,return_inverse=True)
    V=np.array([pos[i] for i in ids.tolist()])
    ne=len(gmsh.model.mesh.getElementsByType(tet)[0])
    q10=gmsh.model.mesh.getElementQualities(gmsh.model.mesh.getElementsByType(tet)[0],'minSICN')
    M={'pos':pos,'nif':extra['nif']}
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

def sif_mag(q,keys,relax=1.0):
    assert not q['bcs'],'magnetics takes no face conditions; remove them (coil and magnet are set in the part material)'
    mats=q['mats']; n=len(mats); coils=[i for i,m in enumerate(mats) if float(m.get('NI',0) or 0)]
    o=['Header\n Mesh DB "." "p"\nEnd',
       'Simulation\n Coordinate System = Cartesian 3D\n Simulation Type = Steady\n Steady State Max Iterations = 1\n Post File = "case.vtu"\n Ascii Output = True\nEnd']
    S=[]
    if coils: S.append('Equation = CoilSolver\n Procedure = "CoilSolver" "CoilSolver"\n Linear System Solver = Iterative\n Linear System Iterative Method = BiCGStab\n Linear System Preconditioning = ILU2\n Linear System Max Iterations = 1000\n Linear System Convergence Tolerance = 1e-8\n Coil Closed = Logical True\n Narrow Interface = Logical True\n Calculate Elemental Fields = Logical True\n Fix Input Current Density = True')
    S.append('Equation = MGDynamics\n Procedure = "MagnetoDynamics" "WhitneyAVSolver"\n'+(' Fix Input Current Density = True\n jfix: Linear System Iterative Method = idrs\n jfix: Linear System Preconditioning = ILU1\n Use Elemental CoilCurrent = True\n' if coils else '')
        +' Linear System Solver = Iterative\n Linear System Iterative Method = BiCGStabl\n BiCGStabl Polynomial Degree = 6\n Linear System Preconditioning = none\n Linear System Max Iterations = 3000\n Linear System Convergence Tolerance = 1e-8\n Linear System Abort Not Converged = False')
    S.append('Equation = MGDynamicsCalc\n Procedure = "MagnetoDynamics" "MagnetoDynamicsCalcFields"\n Calculate Nodal Fields = True\n Calculate Elemental Fields = False\n Calculate Magnetic Flux Density = True\n Linear System Solver = Iterative\n Linear System Symmetric = True\n Linear System Iterative Method = CG\n Linear System Preconditioning = ILU0\n Linear System Max Iterations = 5000\n Linear System Convergence Tolerance = 1e-8')
    bh=[bh_table(m) for m in mats]
    if any(bh):
        # saturation: Newton iterations on the AV solver (damped Picard on the retry)
        i=next(i for i,x in enumerate(S) if 'WhitneyAVSolver' in x)
        S[i]+=(f'\n Nonlinear System Max Iterations = {40 if relax==1 else 150}\n Nonlinear System Convergence Tolerance = 1e-5\n Nonlinear System Relaxation Factor = {relax}'
            +('\n Newton-Raphson Iteration = Logical True' if relax==1 else ''))
    ids=list(range(1,len(S)+1))
    o+= [f'Solver {i+1}\n {s}\nEnd' for i,s in enumerate(S)]
    o.append(f'Equation 1\n Active Solvers({len(ids)-(1 if coils else 0)}) = {" ".join(map(str,ids[1 if coils else 0:]))}\nEnd')
    if coils: o.append(f'Equation 2\n Active Solvers({len(ids)}) = {" ".join(map(str,ids))}\nEnd')
    AX=((1,0,0),(0,1,0),(0,0,1))
    for i in range(n+1):
        coil=i in coils
        o.append(f'Body {i+1}\n Target Bodies(1) = {i+1}\n Equation = {2 if coil else 1}\n Material = {i+1}\nEnd')
        m=mats[i] if i<n else {}
        M=f"Material {i+1}\n Relative Permeability = {float(m.get('mur',1) or 1)}\n Relative Permittivity = 1\n"
        if coil: M+=' Electric Conductivity = 1\n'
        if i<n and bh[i]:
            M+=' H-B Curve = Variable "dummy"\n  Real Cubic Monotone\n'+''.join(f'   {b:.9g} {h:.9g}\n' for b,h in bh[i])+'  End\n'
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
        o.append(f'Boundary Condition {k+1}\n Target Boundaries(1) = {k+1}\n'+(' AV {e} = 0\n AV = 0\n jfix = Real 0\n' if far else '')+'End')
    return '\n'.join(o)+'\n'

def sif(q,nn,keys,areas,st_out=None,nif=0):
    st_out={} if st_out is None else st_out
    if is_mag(q): return sif_mag(q,keys)
    if is_ac(q): return sif_ac(q,nn,keys)
    B=q['bcs']; types={b['type'] for b in B}; fl=[bool(m.get('fl')) for m in q['mats']]
    assert 'imped' not in types,'impedance needs a sound source'
    turb=bool(q.get('turb')); two=bool(q.get('fsi2'))
    flow=any(fl)
    if flow: assert {'inlet','outlet'}<=types,'flow needs an inlet and an outlet face'
    else: assert not types&{'inlet','outlet'},'inlet/outlet need a fluid part'
    cur=bool(types&{'volt','amp'}); heat=cur or bool(types&{'temp','flux','conv'}); st=bool(types&{'fix','force','press'})
    assert not st or not all(fl),'structural loads need a solid part'
    assert heat or st or flow,'no boundary condition'
    assert not st or 'fix' in types,'structural loads need a fixed face'
    assert not heat or types&{'temp','conv'},'heat needs a temperature or convection face'
    assert not cur or 'volt' in types,'current needs a voltage face'
    assert not turb or flow,'turbulence needs a fluid part with inlet and outlet'
    assert not two or (flow and st),'two-way FSI needs fluid flow and structural conditions on a solid'
    assert not two or nif,'two-way FSI: the fluid and solid parts do not touch'
    if flow:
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
    for e,isfl in ((1,False),(2,True)):
        FLU=('Navier','Heat Equation','Distance','SST K-Omega','Mesh Update')
        a=[str(i+1) for i,s in enumerate(S) if (any(x in s for x in FLU) if isfl else not any(x in s for x in FLU if x!='Heat Equation'))]
        if isfl not in fl: continue
        assert a,'a solid part has no physics; select only the fluid part'
        o.append(f'Equation {e}\n Active Solvers({len(a)}) = {" ".join(a)}\n'+(' Convection = Computed\n' if isfl else '')+'End')
    if cur: o.append('Body Force 1\n Joule Heat = Logical True\nEnd')
    for i,m in enumerate(q['mats']):
        o.append(f'Body {i+1}\n Target Bodies(1) = {i+1}\n Equation = {2 if fl[i] else 1}\n Material = {i+1}\n'+(' Body Force = 1\n' if cur and not fl[i] else '')+'End')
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
                opening={B[m]['type'] for m in key if m<len(B)}&{'inlet','outlet'}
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
            elif t=='outlet': L['Normal-Tangential Velocity']='True'; L['Velocity 2']=0; L['Velocity 3']=0; L['External Pressure']=v[0]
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

def read_vtu(fn):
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
    for key,name,_,nc in FIELDS:
        k=name if name in found else next((k for k in found if name in k and not k.startswith(('mesh ','coil '))),None)
        if k is None: continue
        x=arr(found[k]); c=int(found[k].get('NumberOfComponents',1))
        if c<nc or x.size!=c*nn: bad.append(f'{k}: {x.size} values, {c} components'); continue
        f[k]=x.reshape(nn,c) if nc>1 else x.reshape(nn,c)[:,0]
    assert not bad,f'{fn}: broken result arrays for {nn} nodes: '+'; '.join(bad)
    return P.reshape(nn,3),con[start[:,None]+np.arange(4)],f

def run(cmd):
    r=subprocess.run(cmd,capture_output=True,text=True); out=r.stdout+r.stderr; log.append(out[-3000:])
    assert r.returncode==0,cmd[0]+' failed'
    return out

def unconverged(out,tol):
    # last steady-state relative change of every solver (Elmer exits 0 even when it did not converge)
    last={}
    for m in re.finditer(r'ComputeChange: SS \(ITER=\d+\) \(NRM,RELC\): \(\s*\S+\s+(\S+)\s*\) :: (.+)',out):
        last[m.group(2).strip()]=float(m.group(1))
    return [f'{k}: {v:.1e}' for k,v in last.items() if v>tol]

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

def ccx_inp(q,M):
    B=q['bcs']; types={b['type'] for b in B}; mats=q['mats']
    assert not any(m.get('fl') for m in mats) and not types&{'inlet','outlet'},'CalculiX does not solve fluid flow; use the multiphysics (Elmer) button'
    assert not types&{'volt','amp','psrc','imped'} and not is_mag(q),'electric, acoustic and magnetic problems run with the multiphysics (Elmer) button'
    heat=bool(types&{'temp','flux','conv'}); st=bool(types&{'fix','force','press'})
    assert heat or st,'no boundary condition'
    assert not st or 'fix' in types,'structural loads need a fixed face'
    assert not heat or types&{'temp','conv'},'heat needs a temperature or convection face'
    n_t=int(q.get('steps',1)); assert 1<=n_t<=40,'steps must be 1..40'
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
        o+= [f'*MATERIAL, NAME=M{i+1}','*ELASTIC',f"{m['E']},{m['nu']}",'*DENSITY',f"{m['rho']*1e-12:.6g}",'*CONDUCTIVITY',f"{m['k']}",
             '*SPECIFIC HEAT',f"{m.get('cp',460)*1e6:.6g}"]
        if heat: o+=[f"*EXPANSION, ZERO={q['Tref']}",f"{m['alpha']}"]
        o+=[f'*SOLID SECTION, ELSET=P{i+1}, MATERIAL=M{i+1}']
    if heat: o+=['*INITIAL CONDITIONS, TYPE=TEMPERATURE',f"NALL,{q['Tref']}"]
    fix=set(); temp={}; cload={}; cflux={}; film=[]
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
            elif t=='temp': temp.update({x:v[0] for x in tri})
            elif t=='conv': film.append(f'{own[0][0]},F{own[0][1]},{v[1]},{v[0]*1e-3:.9g}')
            elif t in ('force','press','flux'):
                for N,nA in g:
                    dA=np.linalg.norm(nA)
                    for j,x in enumerate(tri):
                        if t=='flux': cflux[x]=cflux.get(x,0)+v[0]*1e-3*N[j]*dA
                        else:
                            vec=np.array(v,float)/area*dA if t=='force' else -v[0]*nA
                            cload[x]=cload.get(x,np.zeros(3))+N[j]*vec
    trans=n_t>1
    o+=['*STEP, INC=1000']
    proc='*STATIC' if not heat else ('*UNCOUPLED TEMPERATURE-DISPLACEMENT' if st else '*HEAT TRANSFER')+(', DIRECT' if trans else ', STEADY STATE')
    o+=[proc]+([f"{q['dur']/n_t:.9g},{q['dur']:.9g}"] if trans else [])
    if fix or temp:
        o+=['*BOUNDARY']+[f'{x},1,3' for x in sorted(fix)]+[f'{x},11,11,{v}' for x,v in sorted(temp.items())]
    if cload: o+=['*CLOAD']+[f'{x},{a+1},{v[a]:.9g}' for x,v in sorted(cload.items()) for a in range(3) if abs(v[a])>1e-12]
    if cflux: o+=['*CFLUX']+[f'{x},11,{v:.9g}' for x,v in sorted(cflux.items())]
    if film: o+=['*FILM']+film
    o+=['*NODE FILE',','.join((['U'] if st else [])+(['NT'] if heat else []))]
    if st: o+=['*EL FILE','S']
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

def ccx_solve(q,M,out):
    open('case.inp','w').write(ccx_inp(q,M))
    log_=run(['ccx','-i','case'])
    assert '*ERROR' not in log_,'CalculiX error: '+log_[log_.index('*ERROR'):][:600]
    res=read_frd(open('case.frd').read()); assert res,'CalculiX gave no result'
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
    out['frames']=frames
    out['times']=[q['dur']/q['steps']*(i+1) for i in range(nfr)] if q['steps']>1 else [0]

def solve(q):
    V,F,st,keys,areas,M=mesh(q)
    out={'p':V.round(5).ravel().tolist(),'f':F.ravel().tolist(),'t':[],'frames':[{}],'times':[0],'stats':st,'warn':[]}
    if q['engine']=='ccx': ccx_solve(q,M,out)
    elif q['engine']=='elmer':
        if is_ac(q):  # at least 8 quadratic elements per wavelength
            need_h=min(float(m['c']) for m in q['mats'])/float(q['freq'])*1000/8
            if float(q['h'])>need_h*1.01:
                out['warn'].append(f'element size reduced to {need_h:.3g} mm for this frequency')
                V,F,st,keys,areas,M=mesh(dict(q,h=need_h))
                out.update(p=V.round(5).ravel().tolist(),f=F.ravel().tolist(),stats=st)
        run(['ElmerGrid','14','2','p.msh','-out','p','-scale','0.001','0.001','0.001'])
        open('case.sif','w').write(sif(q,st['nn'],keys,areas,st,M['nif']))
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
        if 're' in st:
            if st['re']>4000 and not q.get('turb'): out['warn'].append(f"Re={st['re']:.3g} is turbulent: enable the turbulence model")
            if st['re']<2300 and q.get('turb'): out['warn'].append(f"Re={st['re']:.3g} is laminar: the turbulence model should be off")
        import glob
        files=sorted(glob.glob('**/case*.vtu',recursive=True)); assert files,'no result file'
        frames=[]
        for fn in files:
            points,T,f=read_vtu(fn)
            if not frames:
                used,inv=np.unique(T,return_inverse=True); P=points[used]*1000
                out['p']=P.round(5).ravel().tolist(); out['t']=inv.ravel().tolist()
                out['f']=cKDTree(P).query(V)[1][F].ravel().tolist()
            r={}
            if 'acoustic re' in f: f={'acoustic re':np.hypot(f['acoustic re'],f['acoustic im'])}
            if is_mag(q): f={k:v for k,v in f.items() if k=='magnetic flux density'}
            for key,name,scale,nc in FIELDS:
                k=name if name in f else None
                if k:
                    x=np.linalg.norm(f[k],axis=1) if nc>1 else f[k]
                    r['Ac' if key=='Ar' else key]=[float(f'{v:.5g}') for v in x[used]*scale]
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
