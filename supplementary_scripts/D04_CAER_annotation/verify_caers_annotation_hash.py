from pathlib import Path
import hashlib,json
B=Path(__file__).resolve().parent
j=json.loads((B/'caers_source_and_protocol.json').read_text());data=(B/'test.txt').read_bytes();h=hashlib.sha256(data).hexdigest();assert h==j['local_sha256']==j['download_sha256'] and len(data)==j['download_bytes']==j['local_bytes'];assert j['verified_immutable_readme'] and j['download_matches_local'];res={'bytes':len(data),'sha256':h,'matches_recorded_download_fingerprint':True,'source_commit':j['commit'],'source_readme':j['readme_url'],'download_url':j['published_download_url']};(B/'annotation_hash_verification.json').write_text(json.dumps(res,indent=2));print(res)
