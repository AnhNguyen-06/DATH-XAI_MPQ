import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

# Small synthetic tests must not create a large CPU thread pool.
torch.set_num_threads(1)
