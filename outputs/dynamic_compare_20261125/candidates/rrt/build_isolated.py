#!/usr/bin/python3
"""Compile one translation unit and link only into a separate output directory."""
import argparse, hashlib, shlex, subprocess
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('workspace',type=Path)
parser.add_argument('source',type=Path)
parser.add_argument('out',type=Path)
args=parser.parse_args()
workspace=args.workspace.resolve()
out=args.out.resolve()
if out==workspace or workspace/'devel' in out.parents or out==workspace/'devel' or workspace/'src' in out.parents or out==workspace/'src':
    raise ValueError('isolated output directory required')
out.mkdir(parents=True,exist_ok=True)
cmake=workspace/'build/mm_remani_planner/path_searching/CMakeFiles/path_searching.dir'
work=cmake.parent.parent
config={}
for line in (cmake/'flags.make').read_text().splitlines():
    if ' = ' in line:
        k,v=line.split(' = ',1);config[k]=shlex.split(v)
flags=config['CXX_FLAGS']+config['CXX_DEFINES']+config['CXX_INCLUDES']
source=args.source.resolve()
subprocess.run(['/usr/bin/c++',*flags,'-g0','-ffile-prefix-map='+str(source)+'='+str(workspace/'src/mm_remani_planner/path_searching/src/rrt.cpp'),'-o',str(out/'rrt.o'),'-c',str(source)],check=True)
cmd=shlex.split((cmake/'link.txt').read_text())
if not cmd[cmd.index('-o')+1].endswith('/devel/lib/libpath_searching.so') or cmd.count('CMakeFiles/path_searching.dir/src/rrt.cpp.o')!=1:
    raise ValueError('unexpected generated link command')
cmd[cmd.index('-o')+1]=str(out/'libpath_searching.so')
cmd[cmd.index('CMakeFiles/path_searching.dir/src/rrt.cpp.o')]=str(out/'rrt.o')
subprocess.run(cmd,cwd=work,check=True)
subprocess.run(['strip','--strip-debug',str(out/'libpath_searching.so')],check=True)
print(hashlib.sha256((out/'libpath_searching.so').read_bytes()).hexdigest())
