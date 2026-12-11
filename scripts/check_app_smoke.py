
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]

failures = 0


def check(name, condition):
    global failures
    print(("PASS: " if condition else "FAIL: ") + name)
    if not condition:
        failures += 1


at = AppTest.from_file(
    str(ROOT / "app" / "app.py"),
    default_timeout=120,
)
at.run()

for exception in at.exception:
    print("EXCEPTION:", exception.value)

check("app runs without exceptions", len(at.exception) == 0)

tab_labels = [tab.label for tab in at.tabs]
print("Tabs:", tab_labels)

for label in (
    "Explain Prediction",
    "Review → Profile",
    "Recommendations",
):
    check(f"tab present: {label}", label in tab_labels)

button_keys = [button.key for button in at.button]
print("Button keys:", button_keys)

for key in ("absa_submit", "rec_generate"):
    check(f"button present: {key}", key in button_keys)

sidebar_inputs = at.sidebar.text_input

check(
    "sidebar profile ID defaults to cinemind_app_demo",
    len(sidebar_inputs) == 1
    and sidebar_inputs[0].value == "cinemind_app_demo",
)

print(
    "\nRESULT:",
    "ALL CHECKS PASSED" if failures == 0 else "FAILURES FOUND",
)
sys.exit(1 if failures else 0)
