"""Exercise degenerate continuation inputs through the deployed native search library."""
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest


class ShortSearchTest(unittest.TestCase):
    def test_incomplete_base_route_returns_no_path(self):
        root = Path(__file__).resolve().parents[3]
        source = r'''
#include <path_searching/sample_mani_RRT.h>
#include <cassert>
int main() {
  mani_sample::SampleMani sampler;
  Eigen::VectorXd arm=Eigen::VectorXd::Zero(6);
  std::vector<Eigen::Vector3d> base;
  const std::vector<double> no_times;
  for(int count=0;count<=2;++count) {
    std::vector<std::vector<Eigen::VectorXd>> paths(1);
    std::vector<std::vector<double>> yaws(1);
    std::vector<int> gears(1);
    std::vector<Eigen::VectorXd> times(1);
    assert(!sampler.sampleManiSearch(true,arm,arm,base,base,no_times,{},1,
                                     paths,gears,yaws,times));
    assert(paths.empty() && gears.empty() && yaws.empty() && times.empty());
    if(count<2) {
      sampler.init(base,base,no_times);
      assert(!sampler.search(arm,arm));
    }
    base.push_back(Eigen::Vector3d::Zero());
  }
}
'''
        with tempfile.TemporaryDirectory() as temp:
            exe = Path(temp)/'check'
            flags = shlex.split(subprocess.check_output(
                ['pkg-config','--cflags','path_searching','pcl_conversions','cv_bridge','eigen3','ompl'],text=True))
            subprocess.run(['c++','-std=c++14',*flags,'-x','c++','-','-x','none','-o',str(exe),
                            '-L'+str(root/'devel/lib'),'-lpath_searching',
                            *shlex.split(subprocess.check_output(['pkg-config','--libs','roscpp'],text=True))],
                           input=source,text=True,check=True)
            subprocess.run([str(exe)],check=True)


if __name__ == '__main__':
    unittest.main()
