"""Runs an ONNX graph with PyTorch, so the audio model works on an AMD card (onnxruntime has no AMD support here).

Only the operations that HuBERT graph uses. The input always has the same size, so every shape calculation is done once,
on the processor, and only the arithmetic runs on the graphics card.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import numpy_helper


def _attrs(node: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for a in node.attribute:
        v = onnx.helper.get_attribute_value(a)
        out[a.name] = numpy_helper.to_array(v) if isinstance(v, onnx.TensorProto) else v
    return out


class OnnxTorch:
    def __init__(self, path: str, device: str = "cuda"):
        graph = onnx.load(path).graph
        self.device = device
        self.input, self.output = graph.input[0].name, graph.output[0].name
        self.const: dict[str, torch.Tensor] = {}
        for t in graph.initializer:
            self.const[t.name] = self._place(torch.from_numpy(numpy_helper.to_array(t).copy()))
        self.nodes = [(n.op_type, list(n.input), n.output[0], _attrs(n)) for n in graph.node]
        self._fold()
        # The graph ends by picking clip 0 of a batch of one; without that, a whole batch can be run at once.
        op, ins, _out, _a = self.nodes[-1]
        if op == "Gather" and ins[1] in self.const and self.const[ins[1]].numel() == 1:
            self.output, self.nodes = ins[0], self.nodes[:-1]

    def _place(self, t: torch.Tensor) -> torch.Tensor:
        return t.to(self.device) if t.is_floating_point() and t.ndim > 0 else t

    def _fold(self) -> None:
        """Drop everything that does not depend on the sound itself."""
        keep = []
        for op, ins, out, attrs in self.nodes:
            if op == "Constant":
                self.const[out] = self._place(torch.from_numpy(np.array(attrs["value"])))
            elif op == "Identity" and ins[0] in self.const:
                self.const[out] = self.const[ins[0]]
            else:
                keep.append((op, ins, out, attrs))
        self.nodes = keep
        self._ready_for: tuple | None = None

    def _specialise(self, size: tuple) -> None:
        values = dict(self.const)
        values[self.input] = torch.zeros(size, device=self.device)
        moving, steps = {self.input}, []
        for op, ins, out, attrs in self.nodes:
            res = self._run(op, [values[i] if i else None for i in ins], attrs)
            values[out] = res
            if op != "Shape" and any(i in moving for i in ins):
                moving.add(out)
                steps.append((op, ins, out, attrs))
        used = {i for _o, ins, _out, _a in steps for i in ins if i and i not in moving}
        self._steps, self._fixed, self._ready_for = steps, {k: values[k] for k in used}, size
        last: dict[str, int] = {}
        for k, (_op, ins, _out, _a) in enumerate(steps):
            for i in ins:
                last[i] = k
        self._drop = [[i for i in set(ins) if last[i] == k and i in moving and i != self.output]
                      for k, (_op, ins, _o, _a) in enumerate(steps)]

    @torch.no_grad()
    def __call__(self, audio: torch.Tensor) -> torch.Tensor:
        if self._ready_for != tuple(audio.shape):
            self._specialise(tuple(audio.shape))
        values = dict(self._fixed)
        values[self.input] = audio
        for (op, ins, out, attrs), drop in zip(self._steps, self._drop):
            values[out] = self._run(op, [values[i] if i else None for i in ins], attrs)
            for name in drop:
                values.pop(name, None)
        return values[self.output]

    def _run(self, op: str, x: list, a: dict[str, Any]) -> torch.Tensor:
        ints = lambda t: [int(v) for v in t.reshape(-1).tolist()]  # noqa: E731
        if op in ("Add", "Sub", "Mul", "Div", "Pow", "MatMul"):
            p, q = x
            if p.device != q.device:
                p, q = (p if p.ndim == 0 else p.to(self.device)), (q if q.ndim == 0 else q.to(self.device))
            if op == "Add":
                return p + q
            if op == "Sub":
                return p - q
            if op == "Mul":
                return p * q
            if op == "Div":
                return p / q if p.is_floating_point() else torch.div(p, q, rounding_mode="trunc")
            if op == "Pow":
                return p * p if q.numel() == 1 and float(q) == 2.0 else p ** q
            return p @ q
        if op == "Identity":
            return x[0]
        if op == "Conv":
            dil, strides, pads = a.get("dilations", [1]), a.get("strides", [1]), a.get("pads", [0, 0])
            v = F.pad(x[0], tuple(pads)) if pads[0] != pads[1] else x[0]
            return F.conv1d(v, x[1], x[2] if len(x) > 2 else None, stride=tuple(strides),
                            padding=pads[0] if pads[0] == pads[1] else 0, dilation=tuple(dil), groups=a.get("group", 1))
        if op == "Erf":
            return torch.erf(x[0])
        if op == "Softmax":
            return torch.softmax(x[0], a.get("axis", -1))
        if op == "Sqrt":
            return torch.sqrt(x[0])
        if op == "ReduceMean":
            return x[0].mean(tuple(a["axes"]), keepdim=bool(a.get("keepdims", 1)))
        if op == "Transpose":
            return x[0].permute(*a["perm"])
        if op == "Reshape":
            shape = ints(x[1])
            shape = [x[0].shape[k] if s == 0 else s for k, s in enumerate(shape)]
            size = int(np.prod(shape))
            if -1 not in shape and x[0].numel() != size and x[0].numel() % size == 0:
                shape[0] *= x[0].numel() // size          # exported for one clip: the first dimension carries the batch
            return x[0].reshape(shape)
        if op == "Shape":
            return torch.tensor(list(x[0].shape), dtype=torch.int64)
        if op == "Gather":
            axis, idx = a.get("axis", 0), x[1]
            if idx.ndim == 0:
                return x[0].select(axis, int(idx))
            return torch.index_select(x[0], axis, idx.reshape(-1).to(x[0].device)).reshape(
                x[0].shape[:axis] + idx.shape + x[0].shape[axis + 1:])
        if op == "Unsqueeze":
            out = x[0]
            for ax in sorted(a["axes"]):
                out = out.unsqueeze(ax)
            return out
        if op == "Concat":
            parts = [t if t.ndim else t.reshape(1) for t in x]
            axis = a["axis"] % parts[0].ndim
            batch = max(t.shape[0] for t in parts)
            if axis and batch > 1:                        # stored constants were exported for one clip
                parts = [t.expand(batch, *t.shape[1:]) if t.shape[0] == 1 else t for t in parts]
            return torch.cat(parts, axis)
        if op == "Slice":
            starts, ends = ints(x[1]), ints(x[2])
            axes = ints(x[3]) if len(x) > 3 and x[3] is not None else list(range(len(starts)))
            out = x[0]
            for s, e, ax in zip(starts, ends, axes):
                out = out.narrow(ax, *(lambda b, f: (b, f - b))(*slice(s, e).indices(out.shape[ax])[:2]))
            return out
        raise NotImplementedError(op)
