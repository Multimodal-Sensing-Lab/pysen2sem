from pathlib import Path
import pandas as pd,json,ast
B=Path(__file__).resolve().parent
source=(B/'emotion.py').read_text();ast.parse(source);assert 'cv2.COLOR_BGR2RGB' in source and 'logits=False' in source and 'enet_b0_8_best_afew' in source and 'engine="onnx"' in source
d=pd.read_csv(B/'emotion_recognition_component_results.csv');x=d[d.status.eq('EMOTION_AVAILABLE')];assert len(x)==23745;assert x.label_match.all();result={'recorded_rows':len(d),'emotion_available_rows':len(x),'label_matches':int(x.label_match.sum()),'max_confidence_absolute_error':float(x.confidence_absolute_error.max()),'max_score_absolute_error':float(x.maximum_score_absolute_error.max()),'wrapper_bgr_to_rgb':True,'wrapper_logits_false':True};(B/'emotion_output_consistency.json').write_text(json.dumps(result,indent=2));print(result)
