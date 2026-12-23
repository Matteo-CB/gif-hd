"""Export pour téléphone et navigateur : ONNX, ONNX INT8, et (avec .venv-export) LiteRT et Core ML.

python -m gifhd.export weights/restaure_x2.pth --formats onnx int8
.venv-export/bin/python -m gifhd.export weights/restaure_x2.pth --formats litert coreml
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from .models import load, count


def to_onnx(m, path, size=96):
    x = torch.rand(1, m.body[0].weight.shape[1], size, size)
    kw = dict(input_names=["x"], output_names=["y"], opset_version=17,
              dynamic_axes={"x": {2: "h", 3: "w"}, "y": {2: "H", 3: "W"}})
    torch.onnx.export(m, x, str(path), dynamo=False, **kw)
    import onnx
    o = onnx.load(str(path))
    for k, v in dict(scale=m.scale, frames=m.frames, gap=int(m.gap), prior=int(m.prior)).items():
        e = o.metadata_props.add()
        e.key, e.value = k, str(v)
    onnx.save(o, str(path))
    return x


def to_int8(src, dst, m, data, skip_first=0):
    """Quantification statique, calibrée sur de vraies séquences."""
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from .restore import stack
    z = np.load(data)["gif"]
    pick = z[np.linspace(0, len(z) - 1, 24).astype(int)]

    class R(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"x": stack(g, 1, m.frames, m.gap, m.prior)} for g in pick])

        def get_next(self):
            return next(self.it, None)

    import onnx
    g = onnx.load(str(src)).graph
    convs = [n.name for n in g.node if n.op_type == "Conv"]
    # la dernière convolution reste en flottant. Protéger aussi la première (skip_first=1) n'apporte rien : mesuré
    quantize_static(str(src), str(dst), R(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    op_types_to_quantize=["Conv", "PRelu"], nodes_to_exclude=convs[:skip_first] + convs[-1:])
    a, b = onnx.load(str(src)), onnx.load(str(dst))
    del b.metadata_props[:]
    b.metadata_props.extend(a.metadata_props)
    onnx.save(b, str(dst))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("weights")
    a.add_argument("--formats", nargs="+", default=["onnx", "int8"], choices=["onnx", "int8", "litert", "coreml"])
    a.add_argument("--data", default="data/train/x2.npz")
    a.add_argument("--size", type=int, nargs=2, default=[270, 480], help="taille fixe pour LiteRT et Core ML")
    o = a.parse_args()
    m, base = load(o.weights), Path(o.weights).with_suffix("")
    print(count(m), "paramètres")
    x = torch.rand(1, m.body[0].weight.shape[1], *o.size)
    if "onnx" in o.formats or "int8" in o.formats:
        to_onnx(m, base.with_suffix(".onnx"))
        print("écrit", base.with_suffix(".onnx"))
    if "int8" in o.formats:
        to_int8(base.with_suffix(".onnx"), f"{base}_int8.onnx", m, o.data)
        print("écrit", f"{base}_int8.onnx")
    if "litert" in o.formats:
        import litert_torch
        litert_torch.convert(m, (x,)).export(f"{base}.tflite")
        print("écrit", f"{base}.tflite")
    if "coreml" in o.formats:
        import coremltools as ct
        e = torch.export.export(m, (x,)).run_decompositions({})
        ct.convert(e, inputs=[ct.TensorType(name="x", shape=x.shape)], minimum_deployment_target=ct.target.iOS17,
                   convert_to="mlprogram").save(f"{base}.mlpackage")
        print("écrit", f"{base}.mlpackage")


if __name__ == "__main__":
    main()
