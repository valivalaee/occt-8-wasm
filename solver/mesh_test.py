# Self-test of mesh_job.py on the real gmsh / CalculiX / Elmer (Actions: run workflow "Mesh" with job = selftest)
import os,sys,tempfile,traceback
import numpy as np, gmsh
import mesh_job as J

def brep(make):
    gmsh.initialize(); make(gmsh.model.occ); gmsh.model.occ.synchronize()
    f=tempfile.mktemp(suffix='.brep'); gmsh.write(f); gmsh.finalize(); return open(f).read()
def box(x,y,z,dx,dy,dz): return brep(lambda o:o.addBox(x,y,z,dx,dy,dz))
def face(axis,val,lo,hi):  # interior points of an axis-aligned rectangle
    a,b=[i for i in range(3) if i!=axis]; out=[]
    for s in np.linspace(.15,.85,4):
        for t in np.linspace(.15,.85,4):
            p=[0,0,0]; p[axis]=val; p[a]=lo[a]+s*(hi[a]-lo[a]); p[b]=lo[b]+t*(hi[b]-lo[b]); out+=p
    return out
def ends(L,y,z): return [face(0,0,(0,0,0),(0,y,z))],[face(0,L,(L,0,0),(L,y,z))]
def bc(t,v,faces): return {'type':t,'v':v,'faces':faces}
def mat(**k):
    m=dict(E=210000,nu=0.3,rho=7850,k=45,sig=6e6,alpha=1.2e-5,mu=0.001,cp=460,c=5900,mur=1,NI=0,Br=0,cax=2,mdir=4,fl=0); m.update(k); return m
def solve(engine,breps,mats,bcs,h,**k):
    q=dict(engine=engine,breps=breps,mats=mats,bcs=bcs,h=h,Tref=20,steps=1,dur=1); q.update(k)
    os.chdir(tempfile.mkdtemp()); J.log.clear()
    o=J.solve(q); o['P']=np.array(o['p']).reshape(-1,3); o['F']={k:np.array(v) for k,v in o['frames'][-1].items()}
    return o
def near(o,p): return int(np.argmin(np.linalg.norm(o['P']-p,axis=1)))

R=[]
def check(name,got,want,tol):
    ok=bool(np.isfinite(got) and abs(got-want)<=tol*abs(want)); R.append(ok)
    print(f"{'PASS' if ok else 'FAIL'} {name}: got {got:.5g}, expected {want:.5g} (±{tol*100:g}%)",flush=True)

def t_ccx_tension():
    a,b=ends(100,10,10)
    o=solve('ccx',[box(0,0,0,100,10,10)],[mat()],[bc('fix',[],a),bc('force',[1000,0,0],b)],5)
    check('CalculiX tension, end displacement mm',o['F']['U'].max(),1000*100/(100*210000),0.03)
    check('CalculiX tension, mid stress MPa',o['F']['S'][near(o,(50,5,5))],10,0.03)
def t_ccx_heat():
    a,b=ends(100,10,10); br=[box(0,0,0,100,10,10)]
    o=solve('ccx',br,[mat()],[bc('temp',[0],a),bc('flux',[1e4],b)],5)
    check('CalculiX heat flux, hot end °C',o['F']['T'].max(),1e4*0.1/45,0.02)
    o=solve('ccx',br,[mat()],[bc('temp',[0],a),bc('conv',[500,100],b)],5)
    check('CalculiX convection, hot end °C',o['F']['T'].max(),100*(500*0.1/45)/(1+500*0.1/45),0.02)
def t_acoustic():
    a,b=ends(500,50,50)
    o=solve('elmer',[box(0,0,0,500,50,50)],[mat(rho=1.204,c=343)],[bc('psrc',[1],a),bc('imped',[0],b)],25,freq=1000)
    check('acoustics, travelling wave min |p| Pa',o['F']['Ac'].min(),1,0.08)
    check('acoustics, travelling wave max |p| Pa',o['F']['Ac'].max(),1,0.08)
def t_magnet():
    def coil(o):
        a=o.addCylinder(0,0,-50,0,0,100,24); b=o.addCylinder(0,0,-50,0,0,100,20); o.cut([(3,a)],[(3,b)])
    o=solve('elmer',[brep(coil)],[mat(NI=1000,cax=2)],[],5)
    check('solenoid, centre flux density mT',o['F']['B'][near(o,(0,0,0))],4e-7*np.pi*1000/np.hypot(0.1,0.044)*1000,0.10)
def t_turbulent():
    a,b=ends(600,20,20)
    o=solve('elmer',[box(0,0,0,600,20,20)],[mat(rho=1000,mu=0.001,fl=1,k=0.6,cp=4182)],[bc('inlet',[1.0],a),bc('outlet',[0],b)],4,turb=True)
    p=o['F']['Pa']; P=o['P']
    mean=lambda x:p[np.abs(P[:,0]-x)<4].mean()
    f=0.316*20000**-0.25
    check('turbulent duct, pressure drop x=350..550 mm, Pa',mean(350)-mean(550),f/0.02*500*0.2,0.30)
    print('warnings:',o['warn'],'stats:',o['stats'])
def t_fsi():
    def fluid(o):
        a=o.addBox(0,0,0,100,20,20); b=o.addBox(40,0,5,4,12,10); o.cut([(3,a)],[(3,b)])
    br=[brep(fluid),box(40,0,5,4,12,10)]
    mats=[mat(rho=1000,mu=1.0,fl=1,k=0.3,cp=2400),mat(E=0.2,nu=0.3,rho=1100)]
    ch=[face(0,0,(0,0,0),(0,20,20))],[face(0,100,(100,0,0),(100,20,20))]
    bcs=[bc('inlet',[0.05],ch[0]),bc('outlet',[0],ch[1]),bc('fix',[],[face(1,0,(40,0,5),(44,0,15))])]
    one=solve('elmer',br,mats,bcs,3); two=solve('elmer',br,mats,bcs,3,fsi2=True)
    u1,u2=one['F']['U'].max(),two['F']['U'].max()
    print(f'one-way deflection {u1:.4g} mm, two-way {u2:.4g} mm, warnings {two["warn"]}')
    check('two-way FSI deflection stays close to one-way for a small deflection',u2,u1,0.5)
    R.append(bool(u1>0 and not two['warn'])); print('PASS' if R[-1] else 'FAIL','two-way FSI coupling converged')

only=sys.argv[1:]
for t in (t_ccx_tension,t_ccx_heat,t_acoustic,t_magnet,t_fsi,t_turbulent):
    if only and t.__name__ not in only: continue
    print('=====',t.__name__,flush=True)
    try: t()
    except Exception as e:
        R.append(False); traceback.print_exc(); print('FAIL',t.__name__,e); print('\n'.join(J.log)[-3000:])
line=f'{sum(R)}/{len(R)} checks passed'; print(line)
if os.environ.get('GITHUB_STEP_SUMMARY'): open(os.environ['GITHUB_STEP_SUMMARY'],'a').write(line+'\n')
sys.exit(0 if all(R) else 1)
