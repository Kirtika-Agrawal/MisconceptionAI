import joblib
from pathlib import Path

model = joblib.load(Path(__file__).resolve().parent.parent / "models" / "best_model.joblib")

answers = [
    "DNS and DHCP are basically the same",
    "DNS turns domain names into IP addresses",
    "no idea",
]
for a, label in zip(answers, model.predict(answers)):
    print(f"{a!r} -> {label}")