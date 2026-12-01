"""Run the sender-to-native seed contract on the production eight-dimensional spline."""
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'src/mm_remani/scripts/mppi'))
from mppi_detour_prefix import encode_prefix


class PrefixTest(unittest.TestCase):
    def setUp(self):
        self.info = dict(selection='obstruction_arc', selected_family='left',
                         mode='whole_body_fallback', base_obstruction_search={'track_id': 7})
        self.snapshot = SimpleNamespace(header=np.zeros(32), track_ids=(7,), fresh=lambda now: True)
        self.snapshot.header[[4, 19, 28]] = 1.
        self.snapshot.header[18] = 99.95
        self.snapshot.header[16] = 1.5
        self.controls = np.tile([.20, .1], (20, 1))
        self.states = np.zeros((21, 17))
        t = np.arange(21)*.15
        self.states[:,0] = .2*(t-.70)
        self.states[:,1] = .03*(t-.70)**2
        self.states[:,2] = np.arctan(.3*(t-.70))
        self.states[:,3] = .20

    def encode(self, sent=(.2,.1)):
        return encode_prefix(self.info, self.states, self.controls, sent, .15,
                             97., 98., 100., self.snapshot)

    def test_scan_expiry_and_braking_suffix(self):
        self.assertEqual(len(self.encode()), 8+4*10)
        self.controls[5,0] = 0.
        self.assertEqual(len(self.encode()), 8+4*6)
        self.controls[1,0] = -1.
        self.assertEqual(self.encode(), [])

    def test_only_matching_delivered_arc(self):
        self.assertEqual(self.encode((.08,.1)), [])
        self.snapshot.track_ids = (9,)
        self.assertEqual(self.encode(), [])
        self.snapshot.track_ids = (7,)
        self.info['mode'] = 'obstacle_retry_brake'
        self.assertEqual(self.encode(), [])
        self.info['mode'] = 'whole_body_fallback'
        self.snapshot.header[19] = 0.
        self.assertEqual(self.encode(), [])
        self.snapshot.header[19] = 1.
        self.info['selection'] = 'obstruction_yield'
        self.assertEqual(self.encode(), [])

    def test_native_consumption_and_fallback(self):
        # Same serialized numeric values as std_msgs/Float64MultiArray on ROS.
        source = r'''
#include <plan_manage/mppi_detour_prefix.hpp>
#include <traj_utils/poly_traj_utils.hpp>
#include <cassert>
#include <iostream>
#include <string>
int main() {
  std::vector<double> wire;
  for (double value; std::cin >> value;) wire.push_back(value);
  const auto hint=mppi_detour::decode(wire);
  assert(hint.track==7 && hint.matches(100.1,100.70,97.,98.));
  assert(!hint.matches(100.27,100.70,97.,98.));
  assert(!hint.matches(100.1,100.70,97.,96.));
  assert(!hint.matches(100.1,100.70,96.,98.));
  assert(!hint.matches(100.1,101.3,97.,98.));
  assert(mppi_detour::decode({}).points.empty());
  auto bad=wire;
  bad[5]=100.3;
  assert(mppi_detour::decode(bad).points.empty());
  bad=wire; bad.back()=-.01;
  assert(mppi_detour::decode(bad).points.empty());
  bad=wire; bad[8]=NAN;
  assert(mppi_detour::decode(bad).points.empty());

  Eigen::MatrixXd head=Eigen::MatrixXd::Zero(8,4), tail=head, inner=Eigen::MatrixXd::Zero(8,2);
  head(0,1)=tail(0,1)=.2;
  head(2,0)=.2; tail(2,0)=.35;
  tail(0,0)=.54; inner.row(0)<<.18,.36; inner.row(2)<<.25,.30;
  Eigen::VectorXd dt=Eigen::VectorXd::Constant(3,.9);
  poly_traj::MinSnapOpt<8> seed;
  seed.reset(head,tail,3); seed.generate(inner,dt);
  const auto native=seed.getTraj(1);
  auto cleared=[](const Eigen::VectorXd&,double,double){return true;};
  assert(std::string(mppi_detour::guide(seed,-1,0.,hint,100.7,cleared))=="gear_or_empty");
  assert(std::string(mppi_detour::guide(seed,1,.7,hint,100.7,cleared))=="anchor_mismatch");
  auto blocked=[](const Eigen::VectorXd&,double,double t){return t<.2;};
  assert(std::string(mppi_detour::guide(seed,1,0.,hint,100.7,blocked))=="prefix_check");
  for (int i=0;i<3;++i) assert((native.getPiece(i).getCoeffMat().array()==seed.getTraj(1).getPiece(i).getCoeffMat().array()).all());
  assert(std::string(mppi_detour::guide(seed,1,0.,hint,100.7,cleared))=="used");
  const auto fit=seed.getTraj(1);
  assert(fit.getPieceNum()==3 && std::abs(fit.getTotalDuration()-dt.sum())<1e-9);
  assert(fit.getPos(.6).y()>.008);
  for(double t=0.;t<2.71;t+=.05) assert((fit.getPos(t)-native.getPos(t)).tail<6>().norm()<.02);
  for (int i:{0,3}) {
    assert((fit.getJuncPos(i)-native.getJuncPos(i)).norm()<1e-8);
    assert((fit.getJuncVel(i)-native.getJuncVel(i)).norm()<1e-8);
    assert((fit.getJuncAcc(i)-native.getJuncAcc(i)).norm()<1e-8);
    assert((fit.getJuncJerk(i)-native.getJuncJerk(i)).norm()<1e-8);
  }
}
'''
        def flags(*packages):
            return shlex.split(subprocess.check_output(['pkg-config', *packages], text=True))
        with tempfile.TemporaryDirectory() as temp:
            executable = Path(temp)/'check'
            subprocess.run(['c++', '-std=c++14', '-I'+str(ROOT/'src/mm_remani_planner/plan_manage/include'),
                            *flags('--cflags','traj_utils','cv_bridge','pcl_conversions','eigen3'),
                            '-x', 'c++', '-', '-x', 'none', '-o', str(executable), *flags('--libs','roscpp')],
                           input=source, text=True, check=True)
            subprocess.run([str(executable)], input=' '.join(map(str,self.encode())), text=True, check=True)


if __name__ == '__main__':
    unittest.main()
