"""Package an independent second screen using new, non-private test inputs."""
import json
from pathlib import Path
from tokenizers import Tokenizer
here=Path(__file__).resolve().parent
job=here.parent/'build/retest/kaggle'
job.mkdir(parents=True,exist_ok=True)
meta=json.loads((here/'manifest.json').read_text())
tokenizer=Tokenizer.from_file(str(next((Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots').glob('*/tokenizer.json'))))
examples=[
 ('Python function returning the shorter string length.', 'def shortest(a, b):\n    return min(len(a), ', 'len'),
 ('Complete this function to square an integer.', 'def square(x):\n    return x *', ' x'),
 ('Return True for an empty list.', 'def empty(items):\n    return len(items) == ', '0'),
 ('Return the final array item in JavaScript.', 'function last(a) { return a[a.length - ', '1'),
 ('SQL query to list every row of users.', 'SELECT * FROM', ' users'),
 ('Raise an exception for invalid values in Python.', 'if n < 0:\n    raise', ' ValueError'),
 ('Make a TypeScript function that negates a boolean.', 'function negate(x: boolean) { return', ' !'),
 ('Python loop over the first five integers.', 'for i in range(', '5'),
 ('Capital of France? One word.', '', 'Paris'),
 ('How many days in a week? Digit only.', '', '7'),
 ('Translate hello to Spanish.', '', 'Hola'),
 ('What is 6 times 7?', '6 × 7 = ', '4'),
]
meta['ids']=[tokenizer.encode(f'<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{a}',add_special_tokens=False).ids for q,a,_ in examples]
meta['gold']=[tokenizer.encode(y,add_special_tokens=False).ids[0] for _,_,y in examples]
s=(here/'sweep.py').read_text().replace('META = None  # replaced by prepare when packaging','META = '+repr(meta))
def change(src,dst):
    global s
    assert s.count(src)==1
    s=s.replace(src,dst)
change("target = ref.log_softmax(-1)", """target = ref.log_softmax(-1)
    expected = torch.tensor(META['gold'],device=device)
    print('Reference expected first-token hits', (gold==expected).tolist(),flush=True)""")
change("'holdout_mean_kl']","'holdout_mean_kl','code_first_token_hits','fact_first_token_hits','holdout_worst_kl','holdout_min_cosine']")
change('kl[:,split:].mean(1)],dim=1)', '''kl[:,split:].mean(1),
                 (logits[:,:split].argmax(-1)==expected[:split]).sum(1),
                 (logits[:,split:].argmax(-1)==expected[split:]).sum(1),
                 kl[:,split:].amax(1),cosine[:,split:].amin(1)],dim=1)''')
compile(s,'screen.py','exec')
(job/'screen.py').write_text(s)
(job/'kernel-metadata.json').write_text(json.dumps(dict(id='mdhaarith/tfactory-q8-10000-code-retest',
 title='TFactory Q8 10000 Code Retest', code_file='screen.py',language='python',kernel_type='script',
 is_private=True,enable_gpu=True,enable_internet=False,enable_tpu=False,
 dataset_sources=['mdhaarith/tfactory-qwen35-q8-gpu-calibration-7022eb55'],
 competition_sources=[],kernel_sources=[],model_sources=[]),indent=2))
