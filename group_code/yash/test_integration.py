"""Host-side tests. No physical robot is commanded."""
import math
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from vision_controller import ControllerConfig, VisionController, TargetObservation, MotionCommand, Esp32Client
from run_closed_loop import AprilTagPoseEstimator
from calibrate_camera import make_board


class Reply:
    def __init__(self,data): self.data=data
    def raise_for_status(self): pass
    def json(self): return self.data

class FakeEsp:
    def __init__(self,fail=None):
        self.seq=3; self.boot=123; self.action='NONE'; self.busy=False; self.polls=0; self.stops=0; self.fail=fail; self.result='idle'
    def get(self,url,params=None,timeout=None):
        if self.busy:
            assert params == {'seq':self.seq,'boot_id':self.boot}
            self.polls+=1
            if self.polls>=2:
                self.busy=False; self.result=self.fail or 'done'
        return Reply(dict(protocol=2,boot_id=self.boot,last_seq=self.seq,busy=self.busy,pca9685_ready=True,outputs_active=True,standing=not self.busy,action=self.action,result=self.result))
    def post(self,url,data,timeout=None):
        if data['action']=='STOP':
            self.stops+=1; self.busy=False; return Reply({'ack':True})
        assert data['boot_id']==self.boot and data['seq']>self.seq and data['cycles']==1
        self.seq=data['seq']; self.action=data['action']; self.busy=True; self.result='running'
        return Reply(dict(ack=True,seq=self.seq,boot_id=self.boot))

class Tests(unittest.TestCase):
    def test_turn_approach_stop(self):
        c=VisionController(ControllerConfig())
        for t,heading,distance,det,expected in [(0, .3,1,True,'TURN_RIGHT'),(1,-.25,1,True,'TURN_LEFT'),(2,.01,.9,True,'FORWARD'),(3,.01,.39,True,'STOP'),(4,None,None,False,'STOP')]:
            c.clear_samples()
            out=c.update(TargetObservation(t,det,heading,distance,1 if det else 0))
            self.assertEqual(out.action,expected)
            self.assertLessEqual(out.cycles,1)
    def test_bad_distance(self):
        c=VisionController(); self.assertEqual(c.update(TargetObservation(0,True,0,-1,1)).action,'STOP')
    def test_http_ack_wait(self):
        client=Esp32Client(settle_s=0); client.session=FakeEsp()
        ack=client.send_and_wait(MotionCommand('TURN_RIGHT',1),poll_s=0)
        self.assertEqual(ack['result'],'done'); self.assertEqual(client.session.polls,2); self.assertEqual(client.seq,4)
    def test_fault_stops(self):
        client=Esp32Client(settle_s=0); client.session=FakeEsp('watchdog')
        with self.assertRaises(RuntimeError): client.send_and_wait(MotionCommand('FORWARD',1),poll_s=0)
        self.assertEqual(client.session.stops,1)
    def test_timeout_stops(self):
        client=Esp32Client(settle_s=0); client.session=FakeEsp()
        with self.assertRaises(TimeoutError): client.send_and_wait(MotionCommand('FORWARD',1),max_wait_s=0)
        self.assertEqual(client.session.stops,1)
    def test_synthetic_tag_pose(self):
        K=np.array([[600.,0.,320.],[0.,600.,240.],[0.,0.,1.]])
        d=np.zeros(5); size=.1
        dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        tag=cv2.aruco.generateImageMarker(dictionary,7,100)
        e=AprilTagPoseEstimator('tag36h11',size,K,d,7)
        # Square at x=+0.10m, z=0.60m: center around u=420px, edge=100px.
        im=np.full((480,640),255,np.uint8); im[190:290,370:470]=tag
        obs,meta=e.detect(cv2.cvtColor(im,cv2.COLOR_GRAY2BGR),0)
        self.assertTrue(obs.detected,meta); self.assertGreater(obs.heading_error_rad,0)
        self.assertAlmostEqual(obs.distance_m,math.hypot(.1,.6),delta=.035)
        self.assertAlmostEqual(obs.heading_error_rad,math.atan2(.1,.6),delta=.03)
        self.assertEqual(VisionController().update(obs).action,'TURN_RIGHT')
        missing,_=e.detect(np.full((480,640,3),255,np.uint8),1); self.assertFalse(missing.detected)
    def test_charuco_dimensions(self):
        b=make_board(7,5,'DICT_4X4_50')
        self.assertAlmostEqual(b.getSquareLength(),.03625,places=6)
        self.assertAlmostEqual(b.getMarkerLength(),.0265,places=6)

if __name__=='__main__': unittest.main(verbosity=2)
