import os,re,json,gzip,time,hashlib,subprocess,tempfile,traceback
import numpy as np, gmsh
import xml.etree.ElementTree as ET
from scipy.spatial import cKDTree
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

job=os.environ['JOB']; assert re.fullmatch(r'[\w-]+',job)
d=os.path.abspath('data/jobs/'+job); t0=time.time(); log=[]
kdf=lambda salt:AESGCM(hashlib.pbkdf2_hmac('sha256',''.join(os.environ['SOLVER_KEY'].split()).encode(),salt,200000,32))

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
        if len(flat)>1:
            _,mp=occ.fragment(flat[:1],flat[1:]); it=iter(mp)
            parts=[[y for _ in t for y in next(it)] for t in parts]
        occ.synchronize()
        used=set()
        for i,t in enumerate(parts):
            v=[g for d,g in t if d==3 and g not in used]; used.update(v)
            assert v,f'part {i+1} lies completely inside another part'
            gmsh.model.addPhysicalGroup(3,v,i+1)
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
        keys=sorted({tuple(sorted(v)) for v in on.values() if v})
        for k,key in enumerate(keys): gmsh.model.addPhysicalGroup(2,[s for s in surf if tuple(sorted(on[s]))==key],k+1)
        rest=[s for s in surf if not on[s]]
        if rest: gmsh.model.addPhysicalGroup(2,rest,len(keys)+1)
        areas=[sum(occ.getMass(2,s) for s in f)*1e-6 for f in faces]
        h=float(q['h'])
        for k,v in {'Mesh.MeshSizeMax':h,'Mesh.MeshSizeMin':h/20,'Mesh.MeshSizeFromCurvature':20,
            'Mesh.Algorithm3D':alg,'Mesh.ElementOrder':2,'Mesh.HighOrderOptimize':2,
            'Mesh.OptimizeNetgen':1,'Mesh.MshFileVersion':2.2}.items(): gmsh.option.setNumber(k,v)
        gmsh.model.mesh.generate(3)
        return keys,areas
    for heal,alg in ((False,10),(False,1),(True,1)):
        try: keys,areas=build(heal,alg); break
        except AssertionError: raise
        except Exception as e:
            log.append(f'gmsh retry: {e}')
            if heal: raise
    gmsh.write('p.msh')
    tags,xyz,_=gmsh.model.mesh.getNodes()
    pos=dict(zip(tags.tolist(),xyz.reshape(-1,3)))
    tri=gmsh.model.mesh.getElementsByType(9)[1].reshape(-1,6)[:,:3]
    ids,inv=np.unique(tri,return_inverse=True)
    V=np.array([pos[i] for i in ids.tolist()])
    ne=len(gmsh.model.mesh.getElementsByType(11)[0])
    q10=gmsh.model.mesh.getElementQualities(gmsh.model.mesh.getElementsByType(11)[0],'minSICN')
    gmsh.finalize()
    return V,inv.reshape(-1,3),{'ne':ne,'nn':len(tags),'qmin':float(min(q10))},keys,areas

def sif(q,nn,keys,areas):
    B=q['bcs']; types={b['type'] for b in B}; fl=[bool(m.get('fl')) for m in q['mats']]
    flow=any(fl)
    if flow: assert {'inlet','outlet'}<=types,'flow needs an inlet and an outlet face'
    else: assert not types&{'inlet','outlet'},'inlet/outlet need a fluid part'
    cur=bool(types&{'volt','amp'}); heat=cur or bool(types&{'temp','flux','conv'}); st=bool(types&{'fix','force','press'})
    assert not st or not all(fl),'structural loads need a solid part'
    assert heat or st or flow,'no boundary condition'
    assert not st or 'fix' in types,'structural loads need a fixed face'
    assert not heat or types&{'temp','conv'},'heat needs a temperature or convection face'
    assert not cur or 'volt' in types,'current needs a voltage face'
    n_t=int(q.get('steps',1)); assert 1<=n_t<=40,'steps must be 1..40'
    assert n_t==1 or q['dur']>0,'duration must be positive'
    def lin(sym):
        if nn<60000: return 'Linear System Solver = Direct\n Linear System Direct Method = Umfpack'
        return ('Linear System Solver = Iterative\n Linear System Iterative Method = BiCGStabl\n BiCGStabl polynomial degree = 4\n'
            ' Linear System Preconditioning = ILU1\n Linear System Max Iterations = 5000\n Linear System Convergence Tolerance = 1e-8\n Linear System Abort Not Converged = True')
    S=[]
    if flow: S.append('Equation = Navier-Stokes\n Procedure = "FlowSolve" "FlowSolver"\n Variable = Flow Solution[Velocity:3 Pressure:1]\n Stabilize = True\n Nonlinear System Max Iterations = 60\n Nonlinear System Convergence Tolerance = 1e-5\n Nonlinear System Newton After Iterations = 5\n Nonlinear System Relaxation Factor = 0.7\n '+lin(0))
    if cur: S.append('Equation = Current\n Procedure = "StatCurrentSolve" "StatCurrentSolver"\n Variable = Potential\n Calculate Joule Heating = True\n '+lin(1))
    if heat: S.append('Equation = Heat Equation\n Procedure = "HeatSolve" "HeatSolver"\n Variable = Temperature\n '+lin(0))
    if st: S.append('Equation = Linear elasticity\n Procedure = "StressSolve" "StressSolver"\n Variable = -dofs 3 Displacement\n Calculate Stresses = True\n '+lin(1))
    o=['Header\n Mesh DB "." "p"\nEnd','Simulation\n Coordinate System = Cartesian 3D\n '+('Simulation Type = Transient\n Timestepping Method = BDF\n BDF Order = 1\n Timestep Intervals = '+str(n_t)+'\n Timestep Sizes = '+str(q['dur']/n_t)+'\n Output Intervals = 1' if n_t>1 else 'Simulation Type = Steady')+'\n Steady State Max Iterations = 1\n Post File = "case.vtu"\n Ascii Output = True\nEnd',
       ]
    for e,isfl in ((1,False),(2,True)):
        a=[str(i+1) for i,s in enumerate(S) if (('Navier' in s or 'Heat Equation' in s) if isfl else 'Navier' not in s)]
        if isfl not in fl: continue
        assert a,'a solid part has no physics; select only the fluid part'
        o.append(f'Equation {e}\n Active Solvers({len(a)}) = {" ".join(a)}\n'+(' Convection = Computed\n' if isfl else '')+'End')
    if cur: o.append('Body Force 1\n Joule Heat = Logical True\nEnd')
    for i,m in enumerate(q['mats']):
        o.append(f'Body {i+1}\n Target Bodies(1) = {i+1}\n Equation = {2 if fl[i] else 1}\n Material = {i+1}\n'+(' Body Force = 1\n' if cur and not fl[i] else '')+'End')
        M=f"Material {i+1}\n Density = {m['rho']}\n Heat Conductivity = {m['k']}\n Electric Conductivity = {m['sig']}\n Youngs Modulus = {m['E']*1e6}\n Poisson Ratio = {m['nu']}\n"
        M+=f" Viscosity = {m.get('mu',0.001)}\n Heat Capacity = {m.get('cp',460)}\n"
        if heat: M+=f" Heat Expansion Coefficient = {m['alpha']}\n Reference Temperature = {q['Tref']}\n"
        o.append(M+'End')
    if n_t>1:
        o.append(f'Initial Condition 1\n Temperature = {q["Tref"]}\n Velocity 1 = 0\n Velocity 2 = 0\n Velocity 3 = 0\n Pressure = 0\nEnd')
        o=[x.replace('\n Equation = ','\n Initial Condition = 1\n Equation = ') if x.startswith('Body ') and not x.startswith('Body Force') else x for x in o]
    o+= [f'Solver {i+1}\n {s}\nEnd' for i,s in enumerate(S)]
    for k,key in enumerate(keys):
        L={}
        for n in key:
            if n==len(B):
                if st and not all(fl): L['FSI BC']='True'
                for a in range(3): L[f'Velocity {a+1}']=0
                continue
            t,v=B[n]['type'],B[n]['v']
            add=lambda name,x:L.__setitem__(name,L.get(name,0)+x)
            if t=='temp': L['Temperature']=v[0]
            elif t=='flux': add('Heat Flux',v[0])
            elif t=='conv': L['Heat Transfer Coefficient']=v[0]; L['External Temperature']=v[1]
            elif t=='inlet': L['Normal-Tangential Velocity']='True'; L['Velocity 1']=-v[0]; L['Velocity 2']=0; L['Velocity 3']=0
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

FIELDS=(('T','temperature',1,1),('P','potential',1,1),('U','displacement',1000,3),('S','vonmises',1e-6,1),('W','velocity',1,3),('Pa','pressure',1,1))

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
        k=next((k for k in found if name in k),None)
        if k is None: continue
        x=arr(found[k]); c=int(found[k].get('NumberOfComponents',1))
        if c<nc or x.size!=c*nn: bad.append(f'{k}: {x.size} values, {c} components'); continue
        f[k]=x.reshape(nn,c) if nc>1 else x.reshape(nn,c)[:,0]
    assert not bad,f'{fn}: broken result arrays for {nn} nodes: '+'; '.join(bad)
    return P.reshape(nn,3),con[start[:,None]+np.arange(4)],f

def run(cmd):
    r=subprocess.run(cmd,capture_output=True,text=True); log.append((r.stdout+r.stderr)[-3000:])
    assert r.returncode==0,cmd[0]+' failed'

try:
    blob=open(d+'/input.enc','rb').read()
    raw=kdf(blob[:16]).decrypt(blob[16:28],blob[28:],None)
    q=json.loads(gzip.decompress(raw) if raw[:2]==b'\x1f\x8b' else raw)
    home=os.getcwd(); os.chdir(tempfile.mkdtemp())
    V,F,st,keys,areas=mesh(q)
    out={'p':V.round(5).ravel().tolist(),'f':F.ravel().tolist(),'t':[],'frames':[{}],'times':[0],'stats':st}
    if q['engine']=='elmer':
        run(['ElmerGrid','14','2','p.msh','-out','p','-scale','0.001','0.001','0.001'])
        open('case.sif','w').write(sif(q,st['nn'],keys,areas)); run(['ElmerSolver','case.sif'])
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
            for key,name,scale,nc in FIELDS:
                k=next((k for k in f if name in k),None)
                if k:
                    x=np.linalg.norm(f[k],axis=1) if nc>1 else f[k]
                    r[key]=[float(f'{v:.5g}') for v in x[used]*scale]
            frames.append(r)
        out['frames']=frames
        dt=q['dur']/q['steps'] if q['steps']>1 else 0
        out['times']=[dt*(i+1) for i in range(len(frames))]
    state={'state':'done','rc':0}; res={'mp':out,'dat':''}
    os.chdir(home)
except Exception as e:
    traceback.print_exc()
    state={'state':'failed','rc':1,'error':f'{type(e).__name__}: {e}'}; res={'log':'\n'.join(log),'dat':''}
state['secs']=round(time.time()-t0,1)
salt,nonce=os.urandom(16),os.urandom(12)
try: open(d+'/result.enc','wb').write(salt+nonce+kdf(salt).encrypt(nonce,gzip.compress(json.dumps(res).encode()),None))
finally: json.dump(state,open(d+'/status.json','w'))
