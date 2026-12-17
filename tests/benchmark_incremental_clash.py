"""Pair-loss benchmark only, using real coordinates; does not run refinement."""
import argparse
import hashlib
import json
import os
import time

import gemmi
import torch

from CryoNetRefine.loss.loss import probe_style_clash_loss
from CryoNetRefine.loss.incremental_clash import IncrementalClash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('--atoms', type=int, default=30000)
    parser.add_argument('--active', type=int, default=1000)
    parser.add_argument('--crops', type=int, default=3)
    parser.add_argument('--tile-size', type=int)
    args = parser.parse_args()
    structure = gemmi.read_structure(args.model)
    xyz, elements, residue, chains = [], [], [], []
    for ci, chain in enumerate(structure[0]):
        for ri, res in enumerate(chain):
            for atom in res:
                xyz.append([atom.pos.x, atom.pos.y, atom.pos.z])
                elements.append(atom.element.atomic_number)
                residue.append(ri)
                chains.append(ci)
    n = min(args.atoms, len(xyz))
    coords = torch.tensor(xyz[:n], device='cuda').unsqueeze(0)
    feats = {'atom_pad_mask': torch.ones(1, n, dtype=torch.bool, device='cuda'),
             'template_atom_present_mask': torch.ones(1, n, dtype=torch.bool, device='cuda'),
             'ref_element': torch.tensor(elements[:n], device='cuda').unsqueeze(0),
             'atom_token_index': torch.arange(n, device='cuda').unsqueeze(0),
             'residue_index': torch.tensor(residue[:n], device='cuda').unsqueeze(0),
             'asym_id': torch.tensor(chains[:n], device='cuda').unsqueeze(0)}
    torch.manual_seed(17)
    cache = IncrementalClash(probe_style_clash_loss, chunk_size=args.tile_size)
    rows = []
    for crop in range(args.crops):
        active = (torch.arange(n, device='cuda') - crop * args.active) % n < min(args.active, n)
        coords[:, active] += torch.randn_like(coords[:, active]) * 0.01
        timings, values, gradients, peak_memory = [], [], [], []
        for loss in (lambda x: probe_style_clash_loss(x, feats, activation='softplus'),
                     lambda x: cache(x, feats, active)):
            x = coords.detach().requires_grad_()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            value, _ = loss(x)
            grad, = torch.autograd.grad(value.sum(), x)
            torch.cuda.synchronize()
            timings.append(time.perf_counter() - t)
            peak_memory.append(torch.cuda.max_memory_allocated() / 1024**3)
            values.append(value.detach().cpu())
            gradients.append(grad[:, active].detach().cpu())
        torch.testing.assert_close(values[0], values[1], rtol=2e-5, atol=2e-4)
        torch.testing.assert_close(gradients[0], gradients[1], rtol=2e-4, atol=2e-4)
        row = {'crop': crop, 'reference_s': timings[0], 'incremental_s': timings[1],
               'speedup': timings[0] / timings[1],
               'reference_peak_allocated_gib': peak_memory[0],
               'incremental_peak_allocated_gib': peak_memory[1],
               'loss_abs_diff': (values[0] - values[1]).abs().max().item(),
               'gradient_max_abs_diff': (gradients[0] - gradients[1]).abs().max().item()}
        rows.append(row)
        print(json.dumps(row), flush=True)
    print(json.dumps({'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
                      'atoms': n, 'active_atoms': args.active, 'rows': rows,
                      'tile_size': cache.chunk_size,
                      'compiled': os.environ.get('CRYONET_REFINE_COMPILE_CLASH', '0') == '1',
                      'input_sha256': hashlib.sha256(open(args.model, 'rb').read()).hexdigest()}), flush=True)


if __name__ == '__main__':
    main()
