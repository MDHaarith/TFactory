"""Generate only tensor offsets and synthetic token IDs for the pinned Q8 file."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path.home()/'.local/src/llama.cpp/gguf-py'))
import gguf
from tokenizers import Tokenizer

model = Path.home() / 'models/Qwen3.5-0.8B-Q8_0.gguf'
cache = Path.home() / '.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots'
tokenizer = Tokenizer.from_file(str(next(cache.glob('*/tokenizer.json'))))
reader = gguf.GGUFReader(str(model))
tensors = {w.name: (int(w.data_offset), list(w.data.shape), w.tensor_type.name)
           for w in reader.tensors if not w.name.startswith('blk.24.')}
examples = [
    ('I have a free afternoon. What would you do?', 'I would'),
    ('Help me make a birthday gift with paper.', 'One simple idea is to'),
    ('How do I make a long bus ride more enjoyable?', 'Here are'),
    ('Invent a city hidden under a lake.', 'Beneath the'),
    ('Write a short apology to a friend.', 'Hey, I'),
    ('Why do clouds look white?', 'Clouds appear white because'),
    ('What is the capital of Japan?', 'The capital of Japan is'),
    ('How should I start learning piano?', 'Start with'),
    ('What makes a good opening scene?', 'A strong opening scene'),
    ('What is fifteen plus seven?', 'The answer is'),
    ('My plants are wilting. What should I check?', 'First, check the'),
    ('Explain a solar eclipse in simple words.', 'A solar eclipse occurs when the'),
]
ids = [tokenizer.encode(f'<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{a}',add_special_tokens=False).ids for q,a in examples]
with model.open('rb') as f:
    digest = hashlib.file_digest(f,'sha256').hexdigest()
manifest = dict(sha=digest,tensors=tensors,ids=ids)
print('Tokens',list(map(len,ids)), 'tensors',len(tensors), 'format',set(t[2] for t in tensors.values()))
out = Path(__file__).parent
(out/'manifest.json').write_text(json.dumps(manifest, default=int))
