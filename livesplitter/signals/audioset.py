"""AudioSet's class indices the sound-event signals use (task 05), for either tagger
(PANNs CNN14, EfficientAT): both predict AudioSet's 527 classes in this order. No PyTorch
here, so the "lite" image (EfficientAT on ONNX Runtime) can import it."""

# AudioSet class indices (class_labels_indices.csv).
SPEECH = 0
APPLAUSE_CLASSES = {"Clapping": 63, "Cheering": 66, "Applause": 67, "Crowd": 69}
MUSIC_CLASSES = {
    "Singing": 27, "Male singing": 32, "Female singing": 33, "Music": 137,
    "Musical instrument": 138, "Guitar": 140, "Electric guitar": 141, "Bass guitar": 142,
    "Acoustic guitar": 143, "Keyboard (musical)": 152, "Piano": 153, "Organ": 155,
    "Synthesizer": 158, "Percussion": 161, "Drum kit": 162, "Drum": 164,
    "Brass instrument": 185, "Violin, fiddle": 191, "Saxophone": 197,
}  # fmt: skip
