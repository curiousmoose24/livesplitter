"""Export EfficientAT's ``mn10_as`` audio tagger to ONNX (the "lite" image's build stage).

EfficientAT (Schmid et al., "Efficient Large-Scale Audio Tagging via Transformer-to-CNN
Knowledge Distillation", 2023; code and weights MIT, https://github.com/fschmid56/EfficientAT)
is a MobileNetV3 trained on AudioSet: about 5 M parameters, mAP 0.471 (PANNs CNN14 16 kHz:
about 80 M, 0.438). The exported graph takes the log-mel ``livesplitter.signals.efficientat``
computes (batch, 128 mels, frames) and gives the 527 AudioSet probabilities (sigmoid
applied), so the runtime needs ONNX Runtime and NumPy only: no PyTorch.

    python export_mn10.py <EfficientAT checkout> <mn10_as_mAP_471.pt> <out.onnx>
"""

import os
import sys
from pathlib import Path

import torch
from torch import nn


class Tagger(nn.Module):
    """log-mel (batch, mels, frames) -> AudioSet class probabilities (batch, 527)."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        logits, _ = self.model(mel.unsqueeze(1))
        return torch.sigmoid(logits)


def main(repo: Path, weights: Path, out: Path) -> None:
    out, weights = out.resolve(), weights.resolve()
    sys.path.insert(0, str(repo))
    os.chdir(repo)  # its helpers read metadata/ relative to the working directory
    from models.mn.model import get_model  # noqa: PLC0415 (the checkout's own package)

    model = get_model(width_mult=1.0, pretrained_name=None, num_classes=527)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    tagger = Tagger(model).eval()
    from models.preprocess import AugmentMelSTFT  # noqa: PLC0415

    # a realistic example to trace with (a 440 Hz tone's log-mel), and to check the result on
    mel = AugmentMelSTFT(n_mels=128, sr=32000, win_length=800, hopsize=320).eval()
    t = torch.arange(32000 * 3) / 32000
    with torch.no_grad():
        # 1 s, repeated end to end to 10 s, as livesplitter feeds it (efficientat.TILE_FRAMES:
        # mn10 says nonsense on short clips)
        second = mel((0.3 * torch.sin(2 * torch.pi * 440 * t))[None])[:, :, 100:201]
        example = second.repeat(2, 1, 10)
        want = tagger(example)
    torch.onnx.export(
        tagger,
        (example,),
        str(out),
        input_names=["mel"],
        output_names=["probs"],
        dynamic_axes={"mel": {0: "batch", 2: "frames"}, "probs": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    import numpy as np  # noqa: PLC0415
    import onnxruntime as ort  # noqa: PLC0415

    got = ort.InferenceSession(str(out)).run(["probs"], {"mel": example.numpy()})[0]
    err = float(np.abs(got - want.numpy()).max())
    top = int(np.argmax(got[0]))
    print(f"check: ONNX vs PyTorch {err:.2e}; a 440 Hz tone is class {top} ({got[0][top]:.2f})")
    if err > 1e-3 or top != 501:  # 501: "Sine wave" (class_labels_indices.csv)
        raise SystemExit("the exported model doesn't match PyTorch")
    print(f"exported {out} ({out.stat().st_size / 2**20:.1f} MB)")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
