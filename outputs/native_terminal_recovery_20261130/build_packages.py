"""Rebuild all C++ objects of each requested deployed target, using its configured catkin flags."""
import os,shlex,subprocess,sys,tempfile,shutil
from pathlib import Path
ws=Path.cwd()
for target in sys.argv[1:]:
 pkg='plan_manage' if target=='remani_planner_node' else target
 here=ws/'build/mm_remani_planner'/pkg
 d=here/f'CMakeFiles/{target}.dir'
 flags=[x for line in (d/'flags.make').read_text().splitlines() if line.startswith('CXX_') for x in shlex.split(line.split('=',1)[1])]
 link=shlex.split((d/'link.txt').read_text())
 with tempfile.TemporaryDirectory(prefix='remani-slow-') as folder:
  work=Path(folder)
  for i,entry in enumerate(link):
   if entry.endswith('.cpp.o'):
    cpp=Path(entry).name[:-2];obj=work/(cpp+'.o')
    print('Compile',cpp,flush=True)
    subprocess.run(['/usr/bin/c++',*flags,'-c',ws/'src/mm_remani_planner'/pkg/'src'/cpp,'-o',obj],check=True)
    link[i]=str(obj)
  idx=link.index('-o')+1;dest=Path(link[idx]);link[idx]=str(work/dest.name)
  subprocess.run(link,cwd=here,check=True)
  stage=dest.with_suffix('.slow-stage')
  shutil.copyfile(work/dest.name,stage);stage.chmod(dest.stat().st_mode);os.replace(stage,dest)
  print('Deployed',dest,flush=True)
