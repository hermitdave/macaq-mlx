import mlx.core as mx
import numpy as np

# Test mx.quantize with mxfp4 mode
W = mx.random.normal((128, 256)).astype(mx.float32)
q, sc = mx.quantize(W, bits=4, group_size=32, mode='mxfp4')
print(f'W shape: {W.shape}')
print(f'q shape: {q.shape}, dtype: {q.dtype}')
print(f'sc shape: {sc.shape}, dtype: {sc.dtype}')
print(f'sc[:3, :5]: {sc[:3, :5]}')

# Also test unpack_mxfp4
from macaq_refine import unpack_mxfp4, pack_mxfp4
sidx, log2s = unpack_mxfp4(q, sc)
print(f'\nAfter unpack_mxfp4:')
print(f'sidx shape: {sidx.shape}')
print(f'log2s shape: {log2s.shape}')
print(f'log2s[:3, :5]: {log2s[:3, :5]}')

# Test pack_mxfp4
packed, scales = pack_mxfp4(sidx, log2s)
print(f'\nAfter pack_mxfp4:')
print(f'packed shape: {packed.shape}')
print(f'scales shape: {scales.shape}')
