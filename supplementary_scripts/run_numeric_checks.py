"""Run the packaged numerical comparisons on saved experiment records."""
from pathlib import Path
import argparse,subprocess,sys
B=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--blink-annotations',type=Path);p.add_argument('--blink-validation',type=Path);p.add_argument('--yolo',type=Path);p.add_argument('--segface-local',type=Path);p.add_argument('--segface-upstream',type=Path);p.add_argument('--repository',type=Path);a=p.parse_args()
D={int(x.name[1:3])+(9 if x.name.startswith('D') else 0):x for x in B.iterdir() if x.is_dir() and x.name[0] in ('A','D') and x.name[1:3].isdigit()}
def run(i,s,*args):
 print(f'\n[{i:02d}] {s}',flush=True);subprocess.run([sys.executable,str(D[i]/s),*map(str,args)],cwd=D[i],check=True)
run(1,'analyze_westlife.py');run(2,'analyze_head_pose_signs.py');run(3,'recompute_head_pose_geodesic.py',D[2]/'aflw_head_pose_results.csv','--output',D[3]/'head_pose_geodesic_summary.csv')
if bool(a.blink_annotations)!=bool(a.blink_validation):p.error('Supply both blink archives together.')
if a.blink_annotations:run(4,'blink_event_diagnostics.py',a.blink_annotations.resolve(),a.blink_validation.resolve(),D[4])
run(4,'summarize_blink_missed_events.py');run(5,'verify_blink_discrepancy.py');run(6,'compare_mouth_openness.py');run(7,'compare_mouth_movement_velocity.py');run(8,'gaze_descriptor_check.py',D[8]/'gaze.py');run(8,'verify_gaze_geometry.py');run(9,'plot_caers_three_confusion_matrices.py');run(13,'verify_caers_annotation_hash.py');run(15,'verify_emotion_output_consistency.py')
if a.yolo:run(11,'inspect_yolo_training_metadata.py',a.yolo.resolve())
if a.segface_local:
 if a.segface_upstream:run(12,'compare_segface_backbones.py',a.segface_local.resolve(),a.segface_upstream.resolve())
 else:run(12,'compare_segface_backbones.py',a.segface_local.resolve(),'--output',D[12]/'segface_local_inventory.json')
if a.repository:run(14,'compare_archived_revisions.py',a.repository.resolve())
subprocess.run([sys.executable,str(B/'T32_CAER'/'recompute_caers_group_summary.py')],check=True)
print('\nNumeric checks completed.')
