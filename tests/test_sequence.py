import json,tempfile,unittest
from pathlib import Path
import cv2
import numpy as np
from stereohand.sequence import LocalSequence

class SequenceTests(unittest.TestCase):
    def test_image_order_rgb_and_per_frame_calibration(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);left=np.zeros((14,28,3),np.uint8);left[:,:,2]=255
            cv2.imwrite(str(p/'left.png'),left);cv2.imwrite(str(p/'right.png'),left[:,:,::-1])
            K=[[100,0,14],[0,100,7],[0,0,1]];T=np.eye(4);T[0,3]=-.12
            spec={'mano_left_basis':'B','intrinsics':K,'right_intrinsics':K,'T_right_from_left':T.tolist(),'frames':[{'frame_id':42+i*3,'timestamp_seconds':i*.1,'left_image':'left.png','right_image':'right.png'} for i in range(2)]}
            spec['frames'][1]['intrinsics']=[[200,0,14],[0,200,7],[0,0,1]]
            (p/'sequence.json').write_text(json.dumps(spec));seq=LocalSequence(p/'sequence.json');batch=seq.batch([1,0])
            self.assertEqual(batch['images'].shape,(1,2,3,14,28));self.assertEqual(batch['images'][0,0,0,0,0],255)
            self.assertEqual(batch['right_images'][0,0,2,0,0],255);self.assertEqual(batch['intrinsics'][0,0,0,0],200)
            self.assertEqual(batch['source_frame_ids'].tolist(),[[45,42]]);self.assertTrue(batch['mano_left_basis_b'].all())
            spec['frames'][1]['timestamp_seconds']=0;(p/'sequence.json').write_text(json.dumps(spec))
            with self.assertRaises(ValueError):LocalSequence(p/'sequence.json')

if __name__=='__main__':unittest.main()
