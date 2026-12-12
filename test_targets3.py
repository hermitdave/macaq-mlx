
import sys
from pathlib import Path
sys.path.insert(0, "/Users/hermit.dave/Projects/ml/macaq-mlx")

# Import the targets_dit function from the committed file
from macaq_dit import targets_dit
import inspect

print("targets_dit source:")
print(inspect.getsource(targets_dit))
