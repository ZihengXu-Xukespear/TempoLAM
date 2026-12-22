import unittest
import numpy as np
import torch
from tempolam.robodojo import NativeTrajectoryReader, issued_command_history, verify_native_token_ids


def fake_ops():
    def compose_state(left_gripper,left_joint,right_gripper,right_joint):
        x=np.zeros((1,60),np.float32);x[0,:len(left_joint)]=left_joint;x[0,7]=left_gripper[0];x[0,8:8+len(right_joint)]=right_joint;x[0,15]=right_gripper[0];return x
    def norm_parts(values,mean,std):return tuple(np.asarray(v,np.float32) for v in values)
    def compose_action(lp,la,lg,rp,ra,rg,w,b,action_length):
        x=np.zeros((action_length,60),np.float32);x[:,0:3]=lp;x[:,3:6]=la;x[:,6:7]=lg;x[:,8:11]=rp;x[:,11:14]=ra;x[:,14:15]=rg;x[:,16:17]=w;x[:,17:20]=b;return x
    def mask(horizon,temporal):
        x=np.zeros((horizon,60),np.int32);x[:,[0,1,2,3,4,5,6,8,9,10,11,12,13,14,16,17,18,19]]=temporal[:,None];return x
    def quantile(value,q01,q99):
        if value.shape!=q01.shape or value.shape!=q99.shape:
            raise ValueError("state and quantiles must have the same shape")
        return np.asarray(value,np.float32)
    def aa(rot):return np.zeros((len(rot),3),np.float32)
    return dict(compose_state=compose_state,normalize_action_parts=norm_parts,compose_action=compose_action,build_action_mask=mask,normalize_quantile=quantile,rotm2aa_batch=aa,resize_image=lambda im,**kw:im)

def trajectory(n=6):
    ident=np.tile(np.eye(3,dtype=np.float32),(n,1,1));pos=np.stack([np.arange(n),np.zeros(n),np.zeros(n)],1).astype(np.float32)
    arm=np.tile(np.arange(6,dtype=np.float32),(n,1))
    proprio={'left_ee_rotm':ident,'right_ee_rotm':ident,'left_ee_pos':pos,'right_ee_pos':pos,'left_gripper_pos':np.arange(n,dtype=np.float32)[:,None],'right_gripper_pos':np.arange(n,dtype=np.float32)[:,None],'left_arm_joint':arm,'right_arm_joint':arm,'waist_pos':np.arange(n,dtype=np.float32)[:,None]}
    nextpos=np.concatenate([pos[1:],pos[-1:]],0); nextident=ident.copy()
    actions={'left_ee_pos':nextpos,'right_ee_pos':nextpos,'left_ee_rotm':nextident,'right_ee_rotm':nextident,'left_gripper_pos':np.concatenate([proprio['left_gripper_pos'][1:],proprio['left_gripper_pos'][-1:]],0),'right_gripper_pos':np.concatenate([proprio['right_gripper_pos'][1:],proprio['right_gripper_pos'][-1:]],0),'waist_pos':np.concatenate([proprio['waist_pos'][1:],proprio['waist_pos'][-1:]],0),'base_vel':np.zeros((n,3),np.float32)}
    return {'num_frames':n,'proprios':proprio,'actions':actions}

class NativeTrajectoryTests(unittest.TestCase):
    def reader(self,horizon=4):
        r=NativeTrajectoryReader.__new__(NativeTrajectoryReader);r.horizon=horizon;r.mean=np.zeros((1,60),np.float32);r.std=np.ones((1,60),np.float32);r.q01=np.zeros((1,60),np.float32);r.q99=np.ones((1,60),np.float32);r.ops=fake_ops();return r
    def test_tail_action_normalization_mask_and_state_history(self):
        r=self.reader();x=r.targets(trajectory(),1)
        self.assertEqual(x['action'].shape,(4,60));self.assertEqual(x['action_mask'].shape,(4,60));self.assertEqual(x['state_history'].shape,(4,60))
        self.assertEqual(x['valid_steps'],4)
        # Three frames remain after index 2 in a five-frame episode; final delta repeats but is masked.
        y=r.targets(trajectory(5),2)
        self.assertEqual(y['valid_steps'],2);np.testing.assert_array_equal(y['action_mask'][:2,0],1);np.testing.assert_array_equal(y['action_mask'][2:,0],0)
        np.testing.assert_allclose(y['action'][0,0:3],[1,0,0]);np.testing.assert_allclose(y['action'][1,0:3],[2,0,0]);np.testing.assert_allclose(y['action'][2,0:3],[2,0,0])
        z=r.targets(trajectory(6),3);np.testing.assert_array_equal(z['state_history'][:,7],[0,0,1,3])
    def test_quantile_stats_with_singleton_batch_axis_keep_state_rows_flat(self):
        r=self.reader()
        r.q01=np.zeros((1,60),np.float32);r.q99=np.full((1,60),2.,np.float32)
        def quantile(x,lo,hi):
            self.assertEqual(x.shape,(1,60))
            self.assertEqual(x.shape,lo.shape)
            self.assertEqual(x.shape,hi.shape)
            return ((2*(x-lo)/(hi-lo+1e-6))-1).clip(-1,1)
        r.ops["normalize_quantile"]=quantile
        targets=r.targets(trajectory(),3)
        self.assertEqual(targets["state_history"].shape,(4,60))
        self.assertEqual(targets["state_raw"].shape,(60,))
        np.testing.assert_allclose(targets["state_history"][:,7],[-1,-1,0,1],atol=1e-6)

    def test_executed_commands_use_chunk_reference(self):
        r=self.reader();cmds=r.executed_commands(trajectory(6),[0,2,4])
        self.assertEqual(len(cmds),5);self.assertAlmostEqual(cmds[0][0],0.);self.assertAlmostEqual(cmds[-1][1],5/25.)
        for start,end,act in cmds:self.assertAlmostEqual(end-start,1/25.);self.assertEqual(act.shape,(60,))
        np.testing.assert_allclose(cmds[2][2][0:3],[1,0,0])

    def test_undispatched_fields_are_only_removed_from_command_history(self):
        r=self.reader();traj=trajectory()
        traj["actions"]["base_vel"][:]=[2.,3.,4.]
        target=r.targets(traj,0)["action"][0]
        np.testing.assert_allclose(target[16:20],[1.,2.,3.,4.])
        issued=r.executed_commands(traj,[0])[0][2]
        np.testing.assert_array_equal(issued[16:20],0)
        np.testing.assert_array_equal(issued[:15],target[:15])
        online=issued_command_history(torch.from_numpy(target))
        np.testing.assert_array_equal(online.numpy(),issued)
        np.testing.assert_allclose(target[16:20],[1.,2.,3.,4.])
    def test_three_camera_batch_shape_and_causal_frames(self):
        from PIL import Image
        class Proc:
            def apply_chat_template(self,messages,**kwargs):
                self.messages=messages;return {'input_ids':torch.ones((1,5),dtype=torch.long)}
        r=self.reader();r.processor=Proc();r.image_factor=32;r.image_max_pixels=160000
        frames=[Image.new('RGB',(32,32),(i,0,0)) for i in range(6)];cams={k:frames for k in ('head','left','right')}
        batch=r.batch(trajectory(),4,'task instruction',['head','left','right'],cams)
        self.assertEqual(batch['state'].shape,(1,4,60));self.assertEqual(batch['action'].shape,(1,4,60));self.assertEqual(batch['action_mask'].shape,(1,4,60))
        videos=[v['video'] for v in r.processor.messages[0]['content'] if v.get('type')=='video']
        self.assertEqual(len(videos),3);self.assertEqual(len(videos[0]),4)
        self.assertEqual([im.getpixel((0,0))[0] for im in videos[0]],[0,0,2,4])
        content=r.processor.messages[0]['content']
        labels=[x['text'] for x in content if x.get('type')=='text'][:3]
        self.assertEqual(labels,["The following observations are from:","# Ego View","# Left-Wrist View"])
        self.assertIn("# Right-Wrist View",[x['text'] for x in content if x.get('type')=='text'])

    def test_native_tokenizer_ids_are_checked(self):
        class Tokenizer:
            def convert_tokens_to_ids(self,tokens):return [151669,151670,151671,151730]
        verify_native_token_ids(Tokenizer())
        class WrongTokenizer:
            def convert_tokens_to_ids(self,tokens):return [1,2,3,4]
        with self.assertRaisesRegex(ValueError,"do not match native XR-1"):
            verify_native_token_ids(WrongTokenizer())

    def test_prepare_paths_are_manifest_relative_and_stride_is_bounded(self):
        import sys,tempfile
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
        import prepare_robodojo
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)/"manifest_dir";base.mkdir()
            row={"id":"episode","trajectory_json":"src/traj.json","visual_features_npz":"cache/visual.npz","language_npy":"cache/lang.npy","camera_frames":{"head":["images/0.png"],"left":["images/0.png"],"right":["images/0.png"]}}
            resolved=prepare_robodojo.resolve_manifest_paths([row],base/"manifest.json")[0]
            self.assertEqual(resolved["trajectory_json"],str((base/"src/traj.json").resolve()))
            self.assertEqual(resolved["camera_frames"]["head"][0],str((base/"images/0.png").resolve()))
            reader=self.reader(horizon=4)
            invalid={"task":"x","split":"train","trajectory_json":"unused","instruction":"i","image_keys":["head","left","right"],"camera_frames":{},"visual_features_npz":"unused","language_npy":"unused"}
            with self.assertRaisesRegex(ValueError,"must not exceed action horizon"):
                prepare_robodojo.export_entry(reader,invalid,base,5,25.,"cpu")
if __name__=='__main__':unittest.main()
