"""Display labels for historical Development ablations."""

MODEL_SPECS = {
    "F1": ("F1", "1 CNN block"),
    "F2": ("F2", "2 CNN blocks"),
    "F3": ("F3", "+ LSTM-64"),
    "F4": ("F5", "No mode\npackage"),
    "F5": ("A1", "No mode\nembedding"),
    "F6": ("A2", "No mode-\ngated experts"),
    "F7": ("A3", "Shared session\nadapter"),
    "F8": ("A4", "No direction\nbranch"),
    "F9": ("F4", "Full DYNAMO\nLSTM-128"),
}
