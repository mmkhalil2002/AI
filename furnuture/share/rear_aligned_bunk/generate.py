from pathlib import Path
import numpy as np, trimesh as t, xml.etree.ElementTree as E, vtk
from vtk.util.numpy_support import vtk_to_numpy
P=Path(__file__).parent; M=P/'meshes'; M.mkdir(exist_ok=True)
colors={'steel':(.16,.18,.19),'wood':(.46,.24,.12),'blue':(.13,.32,.60),'trim':(.62,.73,.85),'rubber':(.06,.06,.07),'gold':(.8,.55,.12),'slat':(.72,.47,.23),'silver':(.65,.66,.68)}
parts={}; group='frame'
def add(m,c): parts.setdefault(group,[]).append((m,c))
def box(p,s,c):
 m=t.creation.box(s);m.apply_translation(p);add(m,c)
def rod(a,b,r=.025,c='steel'):
 a=np.array(a);b=np.array(b);m=t.creation.cylinder(r,np.linalg.norm(b-a),sections=24);m.apply_transform(t.geometry.align_vectors([0,0,1],b-a));m.apply_translation((a+b)/2);add(m,c)
def path(points,r=.022,c='steel'):
 for a,b in zip(points,points[1:]):rod(a,b,r,c)
 for p in points[1:-1]:
  m=t.creation.icosphere(subdivisions=2,radius=r);m.apply_translation(p);add(m,c)
def cushion(p,s,c='blue'):
 # rounded box via convex hull of corner spheres
 pts=[];r=min(s)*.28;v=t.creation.icosphere(subdivisions=2,radius=r).vertices
 for x in [-1,1]:
  for y in [-1,1]:
   for z in [-1,1]:pts.extend(v+np.array([x,y,z])*(np.array(s)/2-r))
 m=t.convex.convex_hull(pts);m.apply_translation(p);add(m,c)
# x length, y depth; front negative. Rear edges of mattresses align at y=.75.
for x in [-1.055,1.65]:
 for y in [-.205,.805]:rod((x,y,0),(x,y,2.14),.035)
 rod((x,-.805,0),(x,-.805,.46),.035)
for z,ys in [(.46,[-.79,.79]),(1.61,[-.19,.79])]:
 for y in ys:box((.2975,y,z),(2.705,.055,.075),'steel')
 for x in [-1.055,1.65]:box((x,sum(ys)/2,z),(.055,ys[1]-ys[0],.075),'steel')
 for x in np.linspace(-1.02,1.61,25):box((x,sum(ys)/2,z+.035),(.065,ys[1]-ys[0]+.035,.025),'slat')
for x in [-1.055,1.65]:
 for z in [.79,1.94]:
  y=.30;w=.84;ya=-.205;yb=.805
  box((x,y,z),(.032,w,.30),'wood')
  for zz in [z-.145,z+.145]:rod((x,ya,zz),(x,yb,zz),.027)
  for yy in [y-w/2,y+w/2]:rod((x,yy,z-.145),(x,yy,z+.145),.021)
for y,end in [(.79,1.65),(-.19,1.13)]:
 a=-1.055;b=end
 path([(a,y,1.61),(a,y,2.06),(a+.08,y,2.14),(b-.08,y,2.14),(b,y,2.06),(b,y,1.61)])
 rod((a,y,1.91),(b,y,1.91),.018)
# Ladder slopes outward to clear lower mattress; x outside drawer/trundle travel.
for x in [1.13,1.58]:
 path([(x,-1.50,.035),(x,-.22,1.65),(x,-.22,2.14)],.026)
for z in np.linspace(.20,1.62,8):
 y=-1.50+(z-.035)/1.615*1.28;box((1.355,y,z),(.47,.105,.028),'rubber');box((1.355,y-.047,z+.016),(.40,.012,.006),'gold')
for x in [1.13,1.58]:rod((x,-.22,1.65),(x,-.19,1.65),.026)
rod((1.58,-.19,2.14),(1.65,-.19,2.14),.025)
group='lower_mattress';cushion((.30,0,.58),(2.6,1.5,.15));
for y in [-.36,.36]:cushion((-.72,y,.70),(.46,.57,.11))
group='upper_mattress';cushion((.35,.30,1.7225),(2.5,.9,.15));cushion((-.63,.30,1.86),(.43,.65,.10))
for i,x in enumerate([-.68,0,.68]):
 group=f'drawer_{i+1}';box((x,-.77,.32),(.62,.035,.16),'wood');box((x,-.52,.25),(.59,.48,.02),'wood')
 for xx in [x-.29,x+.29]:box((xx,-.52,.32),(.02,.48,.14),'wood')
 box((x,-.28,.32),(.59,.02,.14),'wood');rod((x-.075,-.81,.32),(x+.075,-.81,.32),.013,'silver');
 for xx in [x-.075,x+.075]:rod((xx,-.77,.32),(xx,-.81,.32),.012,'silver')
group='trundle';box((0,0,.075),(2.02,1.54,.025),'steel');cushion((0,0,.1625),(2,1.5,.15))
for x in [-.88,.88]:
 for y in [-.62,.62]:rod((x-.025,y,.032),(x+.025,y,.032),.032,'rubber');box((x,y,.066),(.065,.065,.025),'silver')
# export separate material meshes per link
root=E.Element('robot',name='rear_aligned_bunk'); actors=[]
for g,items in parts.items():
 link=E.SubElement(root,'link',name=g)
 for c in colors:
  ms=[m for m,k in items if k==c]
  if not ms:continue
  mesh=t.util.concatenate(ms);name=f'{g}_{c}';f=M/(name+'.obj');f.write_text('mtllib '+name+'.mtl\nusemtl '+c+'\n'+t.exchange.obj.export_obj(mesh,include_color=False));(M/(name+'.mtl')).write_text('newmtl '+c+'\nKd '+' '.join(map(str,colors[c]))+'\nKs .2 .2 .2\nNs 30\n')
  v=E.SubElement(link,'visual');geo=E.SubElement(v,'geometry');E.SubElement(geo,'mesh',filename='meshes/'+f.name);mat=E.SubElement(v,'material',name=c);E.SubElement(mat,'color',rgba=' '.join(map(str,colors[c]))+' 1')
  reader=vtk.vtkOBJReader();reader.SetFileName(str(f));mapper=vtk.vtkPolyDataMapper();mapper.SetInputConnection(reader.GetOutputPort());a=vtk.vtkActor();a.SetMapper(mapper);a.GetProperty().SetColor(*colors[c]);a.GetProperty().SetSpecular(.25 if c=='steel' else .08);a.GetProperty().SetSpecularPower(35);actors.append((g,a))
 if g!='frame':
  movable=g.startswith('drawer') or g=='trundle';j=E.SubElement(root,'joint',name=g+'_joint',type='prismatic' if movable else 'fixed');E.SubElement(j,'parent',link='frame');E.SubElement(j,'child',link=g)
  if movable:E.SubElement(j,'axis',xyz='0 -1 0');E.SubElement(j,'limit',lower='0',upper='1.65' if g=='trundle' else '.45',effort='200',velocity='.2')
E.indent(root);E.ElementTree(root).write(P/'bunk.urdf',encoding='utf-8',xml_declaration=True)
ren=vtk.vtkRenderer();ren.SetBackground(.94,.94,.92);win=vtk.vtkRenderWindow();win.SetOffScreenRendering(1);win.SetSize(1100,900);win.AddRenderer(ren)
for g,a in actors:ren.AddActor(a)
cam=ren.GetActiveCamera();cam.SetPosition(3.5,-5,2.9);cam.SetFocalPoint(0,0,1.05);cam.SetViewUp(0,0,1);cam.ParallelProjectionOn();cam.SetParallelScale(1.65)
def render(name):
 ren.ResetCameraClippingRange();win.Render();w=vtk.vtkWindowToImageFilter();w.SetInput(win);w.Update();p=vtk.vtkPNGWriter();p.SetFileName(str(P/name));p.SetInputConnection(w.GetOutputPort());p.Write()
render('closed.png')
cam.SetPosition(0,0,6);cam.SetFocalPoint(.3,0,0);cam.SetViewUp(0,1,0);cam.SetParallelScale(1.65);render('top.png')
cam.SetViewUp(0,0,1)
for g,a in actors:
 if g.startswith('drawer'):a.SetPosition(0,-.45,0)
 if g=='trundle':a.SetPosition(0,-1.65,0)
cam.SetPosition(3.5,-6,3.4);cam.SetFocalPoint(.2,-.6,1);cam.SetParallelScale(2.1);render('extended.png')
