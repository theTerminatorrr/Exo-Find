"""The exported ONNX model with the same predict() shape as Keras."""
import numpy as np
import onnxruntime as ort

from src.provenance import ROOT


class OnnxModel:
    def __init__(self, path=ROOT / "docs" / "model.onnx"):
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.name = self.session.get_inputs()[0].name

    def predict(self, x, verbose=0):
        # one star at a time: the export may fix the batch size
        return np.concatenate([self.session.run(None, {self.name: x[i:i + 1]})[0]
                               for i in range(len(x))])
