import tempfile
from pathlib import Path
from unittest.mock import patch
import torch
from opal.checkpoint import save
with tempfile.TemporaryDirectory() as d:
    p = Path(d)/'state.pt'
    save({'step':1},p)
    try:
        with patch('torch.save', side_effect=OSError('simulated disk failure')):
            save({'step':2},p)
    except OSError:
        pass
    assert torch.load(p,weights_only=True)['step']==1
    assert not Path(str(p)+'.tmp').exists()
    save({'step':2},p)
    assert torch.load(p,weights_only=True)['step']==2
print('Checkpoint test passed: failed saves preserve the last checkpoint; replacement loads correctly')
