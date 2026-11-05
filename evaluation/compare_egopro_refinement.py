"""Fixed-input six-condition MANO evaluation and scientific visualization."""
from pathlib import Path
import argparse,json,subprocess,shutil
import numpy as np
import cv2
from scipy.spatial.transform import Rotation

CASES=['raw','beta','lsp','sg5','beta_lsp','all','beta_sg5']
NAMES={'raw':'Raw','beta':'Fixed beta','lsp':'Joint LSP','sg5':'SG5','beta_lsp':'Beta + LSP','all':'Beta + LSP + SG5','beta_sg5':'Sequence beta + SG5'}

def align_pose(poses,gt):
    a,b=poses[:,:3,3],gt[:,:3,3]
    u,_,vt=np.linalg.svd((a-a.mean(0)).T@(b-b.mean(0)));fix=np.eye(3);fix[-1,-1]=np.linalg.det(vt.T@u.T)
    R=vt.T@fix@u.T;t=b.mean(0)-R@a.mean(0)
    aligned=poses.copy();aligned[:,:3,:3]=R@poses[:,:3,:3];aligned[:,:3,3]=a@R.T+t
    return aligned,R,t

def acceleration(points,ts):
    dt=np.diff(ts);v=np.diff(points,axis=0)/dt[:,None,None,None]
    return 2*np.diff(v,axis=0)/(dt[:-1]+dt[1:])[:,None,None,None]

def evaluate(root,inputs_path,trajectory_path,render_images=True):
    from stereohand.hand_results import transform_points
    from stereohand.visualization import project,mesh,draw_joints,EDGES
    root=Path(root);web=root/'web';web.mkdir(exist_ok=True);(web/'frames').mkdir(exist_ok=True)
    inp=np.load(inputs_path);poses=np.load(trajectory_path)['camera_to_world'];aligned,R,t=align_pose(poses,inp['gt_c2w'])
    # Cache only renderer/scoring arrays: NPZ indexing otherwise re-decompresses
    # a whole sequence on every frame and repeatedly reads remote storage.
    cases=[case for case in CASES if (root/case/'hands_camera.npz').exists()]
    if 'raw' not in cases:raise ValueError('Raw predictions required')
    display_cases=('raw','beta_sg5') if 'beta_sg5' in cases else ('raw','beta','beta_lsp','all')
    predictions={}
    for case in cases:
        with np.load(root/case/'hands_camera.npz') as archive:
            predictions[case]={key:archive[key] for key in ('joints','vertices','valid','faces','betas')}
    gt=inp['gt'];gv=inp['gt_valid'];ts=inp['timestamps'];common=gv.copy();n=len(ts)
    for p in predictions.values():common&=p['valid']&np.isfinite(p['joints']).all((2,3))
    dt=np.diff(ts);triples=common[:-2]&common[1:-1]&common[2:]
    triples&=((dt[:-1]<1.5*np.median(dt))&(dt[1:]<1.5*np.median(dt)))[:,None]
    gtacc=acceleration(inp['gt_world'],ts);metrics={};curves={};worlds={}
    for c,p in predictions.items():
        j=p['joints'];wj=transform_points(j,aligned);worlds[c]=wj
        err=np.linalg.norm(j-gt,axis=-1)*1000;rel=np.linalg.norm(j-j[:,:,:1]-gt+gt[:,:,:1],axis=-1)*1000
        worlderr=np.linalg.norm(wj-inp['gt_world'],axis=-1)*1000
        acc=acceleration(wj,ts);ae=np.linalg.norm(acc-gtacc,axis=-1);an=np.linalg.norm(acc,axis=-1)
        reproj=[]
        for eye in (0,1):
            jj,gg=j,gt
            if eye:
                T=inp['T_rl'];jj=np.einsum('fij,fskj->fski',T[:,:3,:3],j)+T[:,:3,3][:,None,None];gg=np.einsum('fij,fskj->fski',T[:,:3,:3],gt)+T[:,:3,3][:,None,None]
            K=inp['K' if eye==0 else 'KR'];pj=np.einsum('fij,fskj->fski',K,jj);pg=np.einsum('fij,fskj->fski',K,gg)
            reproj.append(float(np.linalg.norm(pj[...,:2]/pj[...,2:]-pg[...,:2]/pg[...,2:],axis=-1)[common].mean()))
        metrics[c]={'camera_mpjpe_mm':float(err[common].mean()),'root_relative_mpjpe_mm':float(rel[common].mean()),'wrist_abs_z_mm':float(np.abs(j[:,:,0,2]-gt[:,:,0,2])[common].mean()*1000),'world_mpjpe_mm':float(worlderr[common].mean()),'left_reprojection_px':reproj[0],'right_reprojection_px':reproj[1],'world_acceleration_error_m_s2':float(ae[triples].mean()),'world_acceleration_norm_m_s2':float(an[triples].mean()),'beta_temporal_std':float(np.mean([p['betas'][common[:,h],h].std(0).mean() for h in range(2)])),'valid_hands':int(p['valid'].sum()),'gt_hands':int(gv.sum()),'false_positive_slots':int((p['valid'] & ~gv).sum()),'gt_detection_coverage':float((p['valid'] & gv).sum()/gv.sum()),'common_gt_hands':int(common.sum())}
        for hand,label in enumerate(('right','left')):
            metrics[c][f'camera_mpjpe_{label}_mm']=float(err[:,hand][common[:,hand]].mean())
            metrics[c][f'wrist_z_bias_{label}_mm']=float((j[:,hand,0,2]-gt[:,hand,0,2])[common[:,hand]].mean()*1000)
        curves[c]={'mpjpe':[float(err[i][common[i]].mean()) if common[i].any() else None for i in range(n)],'wrist_z_right':[float(j[i,0,0,2]) if p['valid'][i,0] else None for i in range(n)],'wrist_z_left':[float(j[i,1,0,2]) if p['valid'][i,1] else None for i in range(n)],'acceleration_error':[float(ae[i][triples[i]].mean()) if triples[i].any() else None for i in range(n-2)]}
    summary={'frames':n,'scene':'EgoPro Align Chairs / 01d27f3f-756a-4751-a52c-15904aa129c1','metrics':metrics,'common_hands':int(common.sum()),'valid_acceleration_triples':int(triples.sum()),'mano_left_basis':'B','world_alignment':'single camera-center SE3 shared by all conditions; no scale or per-hand fitting','ground_truth':'dataset MANO-derived annotations','camera_trajectory_fixed':True,'selected_postprocess':'whole-sequence beta + SG5' if 'beta_sg5' in cases else None,'historical_lsp_lambda':.5 if 'lsp' in cases else None,'same_forward_auxiliary':True}
    (root/'METRICS.json').write_text(json.dumps(summary,indent=2))
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(14,8));colors=plt.cm.tab10(np.arange(6))
    for c,color in zip(cases,colors):
        ax[0,0].plot(ts,curves[c]['mpjpe'],label=NAMES[c],color=color,lw=1)
        ax[0,1].plot(ts[1:-1],curves[c]['acceleration_error'],label=NAMES[c],color=color,lw=1)
        for h in (0,1):ax[1,h].plot(ts,curves[c]['wrist_z_right' if h==0 else 'wrist_z_left'],label=NAMES[c],color=color,lw=1)
    for h in (0,1):
        truth=gt[:,h,0,2].copy();truth[~gv[:,h]]=np.nan;ax[1,h].plot(ts,truth,'k--',label='GT',lw=1.8)
    for a,title,y in zip(ax.ravel(),['Camera-space hand error','World-space acceleration error','Right wrist depth','Left wrist depth'],['MPJPE (mm)','m/s²','z (m)','z (m)']):a.set(title=title,xlabel='Time (s)',ylabel=y);a.grid(alpha=.2)
    ax[0,0].legend(fontsize=8,ncol=3);ax[1,0].legend(fontsize=8,ncol=3);fig.tight_layout();fig.savefig(web/'metrics.png',dpi=160);plt.close(fig)
    if render_images:
        images=inp['images'];right=inp['right_images'];writers={};chosen=set(np.linspace(0,n-1,6,dtype=int));overview=[]
        writer=cv2.VideoWriter(str(web/'comparison_raw.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),1/np.median(dt),(518*len(display_cases),756))
        if not writer.isOpened():raise RuntimeError('video encoder failed')
        for i in range(n):
            panels={}
            for c,p in predictions.items():
                eyes=[]
                for eye in (0,1):
                    im=(images if eye==0 else right)[i][:,:,::-1].copy();K=inp['K' if eye==0 else 'KR'][i];T=inp['T_rl'][i]
                    def trans(x):return x if eye==0 else x@T[:3,:3].T+T[:3,3]
                    for h,color in enumerate(((240,190,40),(40,160,250))):
                        if p['valid'][i,h]:mesh(im,trans(p['vertices'][i,h]),p['faces'][h],K,color)
                        if gv[i,h]:draw_joints(im,trans(gt[i,h]),K,(75,255,85))
                    cv2.rectangle(im,(0,0),(im.shape[1],26),(20,22,29),-1)
                    error=curves[c]['mpjpe'][i];label=f'{NAMES[c]} | {"L" if eye==0 else "R"} | f{i} | {error:.1f} mm' if error is not None else f'{NAMES[c]} | f{i}'
                    cv2.putText(im,label,(7,18),cv2.FONT_HERSHEY_SIMPLEX,.42,(245,245,245),1,cv2.LINE_AA);eyes.append(im)
                panels[c]=np.concatenate(eyes,0)
                cv2.imwrite(str(web/'frames'/f'{c}_{i:03d}.jpg'),panels[c],[cv2.IMWRITE_JPEG_QUALITY,87])
            wide=np.concatenate([panels[c] for c in display_cases],1);writer.write(wide)
            if i in chosen:overview.append(cv2.resize(wide,(1036,378)))
            if i%25==0:print('VISUALIZE',i,flush=True)
        writer.release()
        ffmpeg=shutil.which('ffmpeg')
        if ffmpeg:
            subprocess.run([ffmpeg,'-y','-loglevel','error','-i',str(web/'comparison_raw.mp4'),'-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(web/'comparison.mp4')],check=True);(web/'comparison_raw.mp4').unlink()
        else:shutil.move(web/'comparison_raw.mp4',web/'comparison.mp4')
        cv2.imwrite(str(web/'overview.jpg'),np.concatenate(overview,0))
    payload={'summary':summary,'cases':cases,'names':NAMES,'curves':curves,'worlds':{c:np.nan_to_num(v).round(5).tolist() for c,v in worlds.items()},'valid':predictions['raw']['valid'].tolist(),'gt':np.nan_to_num(inp['gt_world']).round(5).tolist(),'gt_valid':gv.tolist(),'camera':aligned[:,:3,3].tolist(),'timestamps':ts.tolist(),'source_ids':inp['source_frame_ids'].tolist(),'edges':EDGES}
    (web/'data.js').write_text('const DATA='+json.dumps(payload,separators=(',',':'),allow_nan=False)+';')
    shutil.copy2(Path(__file__).with_name('postprocess_report.html'),web/'index.html')
    (root/'EVALUATION_SUCCESS.json').write_text(json.dumps({'complete':True,'frames':n,'conditions':len(cases),'metrics':'METRICS.json','visualization':'web/index.html'}))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--root',required=True);a.add_argument('--inputs',required=True);a.add_argument('--trajectory',required=True);a.add_argument('--reuse-images',action='store_true');x=a.parse_args();evaluate(x.root,x.inputs,x.trajectory,not x.reuse_images)
