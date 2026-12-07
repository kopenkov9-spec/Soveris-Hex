"""Sparse affine neural DAGs, polynomial neurons and explicit recurrent state.

No agent-specific decision code is executed here. Files contain data, never Python.
Products use square neurons: ab=((a+b)^2-(a-b)^2)/4.
"""
import copy
import json
from pathlib import Path
import numpy as np

ACTIVATIONS = {'linear', 'relu', 'unit', 'signed', 'step', 'square', 'tanh'}


class Circuit:
    """Offline analytical weight authoring; not part of inference decisions."""
    def __init__(self, inputs, states=0):
        self.inputs = inputs
        self.states = states
        self.nodes = []

    def affine(self, *terms, bias=0., activation='linear'):
        weights = {}
        for index, weight in terms:
            weights[int(index)] = weights.get(int(index), 0.) + float(weight)
        pairs = [(i, w) for i, w in weights.items() if w != 0.]
        index = self.inputs + self.states + len(self.nodes)
        self.nodes.append(dict(indices=[i for i, _ in pairs], weights=[w for _, w in pairs],
                               bias=float(bias), activation=activation))
        return index

    def add(self, a, b): return self.affine((a, 1), (b, 1))
    def sub(self, a, b): return self.affine((a, 1), (b, -1))
    def abs(self, a):
        return self.add(self.affine((a, 1), activation='relu'), self.affine((a, -1), activation='relu'))
    def mul(self, a, b):
        p = self.affine((a, 1), (b, 1), activation='square')
        q = self.affine((a, 1), (b, -1), activation='square')
        return self.affine((p, .25), (q, -.25))
    def maximum(self, a, b): return self.add(b, self.affine((a, 1), (b, -1), activation='relu'))
    def minimum(self, a, b): return self.sub(a, self.affine((a, 1), (b, -1), activation='relu'))
    def unit(self, a, gain=1., bias=0.): return self.affine((a, gain), bias=bias, activation='unit')
    def signed(self, a, gain=1.): return self.affine((a, gain), activation='signed')
    def step(self, a, threshold=0.): return self.affine((a, 1), bias=-threshold, activation='step')
    def const(self, value): return self.affine(bias=value)
    def pack(self, name, outputs, state_outputs=(), *, description='', formula='', domain=None):
        return dict(version=1, name=name, inputs=self.inputs, states=self.states, nodes=self.nodes,
                    outputs=list(outputs), state_outputs=list(state_outputs), description=description,
                    formula=formula, domain=domain or [[-1., 1.]] * self.inputs,
                    provenance='analytical; no statistical training', tests=[])


class Network:
    def __init__(self, spec):
        self.spec = copy.deepcopy(spec)
        self.validate(self.spec)
        self.nin = spec['inputs']; self.nstate = spec['states']
        self.state = np.zeros(self.nstate, np.float32)
        count = self.nin + self.nstate + len(spec['nodes'])
        self.values = np.zeros(count, np.float32)
        depths = [0] * (self.nin + self.nstate)
        groups = {}
        for offset, node in enumerate(spec['nodes']):
            depth = 1 + max((depths[i] for i in node['indices']), default=0)
            depths.append(depth)
            groups.setdefault((depth, node['activation']), []).append((self.nin+self.nstate+offset, node))
        self.layers = []
        for (depth, activation), group in sorted(groups.items()):
            width = max(1, max(len(node['weights']) for _, node in group))
            ids = np.zeros((len(group), width), np.int32)
            weights = np.zeros_like(ids, dtype=np.float32)
            for row, (_, node) in enumerate(group):
                n = len(node['weights']); ids[row, :n] = node['indices']; weights[row, :n] = node['weights']
            self.layers.append((np.array([i for i, _ in group]), ids, weights,
                                np.array([n['bias'] for _, n in group], np.float32), activation))
        self.parameters = sum(len(n['weights']) + 1 for n in spec['nodes'])

    @staticmethod
    def validate(spec):
        if spec.get('version') != 1: raise ValueError('Unsupported neural format')
        ni, ns = spec['inputs'], spec['states']
        if not isinstance(ni, int) or not isinstance(ns, int) or not (1 <= ni <= 512 and 0 <= ns <= 512):
            raise ValueError('Invalid input/state dimensions')
        if not 1 <= len(spec['nodes']) <= 8192: raise ValueError('Node budget exceeded')
        for j, node in enumerate(spec['nodes']):
            if node['activation'] not in ACTIVATIONS: raise ValueError('Unknown activation')
            if len(node['indices']) != len(node['weights']) or len(node['indices']) > 1024:
                raise ValueError('Invalid affine matrix')
            if any(not isinstance(i, int) or i < 0 or i >= ni+ns+j for i in node['indices']):
                raise ValueError('Graph must be acyclic; recurrence uses explicit state ports')
            if not np.isfinite([*node['weights'], node['bias']]).all(): raise ValueError('Nonfinite weights')
        if len(spec['state_outputs']) != ns: raise ValueError('State dimensions mismatch')
        if not 1 <= len(spec['outputs']) <= 512: raise ValueError('Output budget exceeded')
        if any(not isinstance(i, int) or i < 0 or i >= ni+ns+len(spec['nodes'])
               for i in spec['outputs']+spec['state_outputs']): raise ValueError('Invalid readout')
        if len(spec['domain']) != ni or np.asarray(spec['domain']).shape != (ni, 2):
            raise ValueError('Invalid input domains')
        if not np.isfinite(spec['domain']).all() or np.any(np.diff(spec['domain'], axis=1) < 0):
            raise ValueError('Invalid input domains')

    def __call__(self, inputs, *, recurrent=True):
        x = np.asarray(inputs, np.float32)
        if x.shape != (self.nin,) or not np.isfinite(x).all(): raise ValueError('Invalid neural input')
        self.values[:self.nin] = x
        self.values[self.nin:self.nin+self.nstate] = self.state if recurrent else 0.
        with np.errstate(over='raise', invalid='raise'):
            for out, ids, w, bias, act in self.layers:
                y = np.sum(self.values[ids] * w, axis=1) + bias
                if act == 'relu': y = np.maximum(y, 0.)
                elif act == 'unit': y = np.clip(y, 0., 1.)
                elif act == 'signed': y = np.clip(y, -1., 1.)
                elif act == 'step': y = (y >= 0.).astype(np.float32)
                elif act == 'square': y = y*y
                elif act == 'tanh': y = np.tanh(y)
                self.values[out] = y
        result = self.values[self.spec['outputs']].copy()
        state = self.values[self.spec['state_outputs']]
        if not np.isfinite(result).all() or not np.isfinite(state).all(): raise ValueError('Nonfinite neural output')
        if recurrent: self.state[:] = state
        return result

    def reset(self): self.state.fill(0.)
    @property
    def allocated_bytes(self):
        return self.state.nbytes + self.values.nbytes + sum(a.nbytes for layer in self.layers for a in layer[:4])

    def export(self, path):
        Path(path).write_text(json.dumps(self.spec, ensure_ascii=False, indent=2), encoding='utf-8')

    @classmethod
    def load(cls, path):
        if Path(path).stat().st_size > 4_000_000: raise ValueError('Module file budget exceeded')
        return cls(json.loads(Path(path).read_text(encoding='utf-8')))

    def altered(self, kind, seed=0):
        """Experimental negative controls only; never used to initialize production agents."""
        spec = copy.deepcopy(self.spec)
        flat = np.array([v for n in spec['nodes'] for v in [*n['weights'], n['bias']]])
        rng = np.random.default_rng(seed)
        if kind == 'zero': flat.fill(0.)
        elif kind == 'shuffle': rng.shuffle(flat)
        elif kind == 'random': flat = rng.normal(0., .5, flat.size)
        else: raise ValueError(kind)
        offset = 0
        for node in spec['nodes']:
            n = len(node['weights']); node['weights'] = flat[offset:offset+n].tolist()
            node['bias'] = float(flat[offset+n]); offset += n+1
        return Network(spec)
