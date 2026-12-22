"""Assemble a private standalone Kaggle GPU script with no external downloads."""
import json
from pathlib import Path

here = Path(__file__).resolve().parent
job = here.parent/'build/kaggle-job'
job.mkdir(parents=True,exist_ok=True)
manifest = json.loads((here/'manifest.json').read_text())
assert len(manifest['tensors']) == 284 and len(manifest['ids'])==12
script = (here/'sweep.py').read_text().replace('META = None  # replaced by prepare when packaging','META = '+repr(manifest))
compile(script,'sweep.py','exec')
(job/'sweep.py').write_text(script)
(job/'kernel-metadata.json').write_text(json.dumps(dict(
 id='mdhaarith/tfactory-q8-active-pruning-10000',
 title='TFactory Q8 Active Pruning 10000',
 code_file='sweep.py',language='python', kernel_type='script',
 is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False,
 dataset_sources=['mdhaarith/tfactory-qwen35-q8-gpu-calibration-7022eb55'],
 competition_sources=[],kernel_sources=[],model_sources=[]),indent=2))
