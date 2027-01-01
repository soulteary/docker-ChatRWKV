from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path("rwkv_pip_package/src").resolve()))
from rwkv.utils import PIPELINE


pipeline = PIPELINE(None, "20B_tokenizer.json")
message = "Hello, RWKV!"
assert pipeline.decode(pipeline.encode(message)) == message
assert pipeline.refine_context("  hello  \n  \n world ") == "\nhello\nworld"
assert pipeline.sample_logits(torch.tensor([1.0, 5.0, 0.0]), top_k=1) == 1
