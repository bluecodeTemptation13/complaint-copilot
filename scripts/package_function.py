"""Build the folder that gets deployed as the Azure Function.

  python -m scripts.package_function          # writes build/function/

Copies only what the deadline tool needs: the function, the calculator, its two
config files and the OpenAPI contract. Nothing else from the repo is deployed.
Then, from build/function (Azure Functions Core Tools, Python 3.11 function app):

  func azure functionapp publish <your-function-app-name> --python
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "function"
FILES = {
    "azure_function/function_app.py": "function_app.py",
    "azure_function/host.json": "host.json",
    "azure_function/requirements.txt": "requirements.txt",
    "src/__init__.py": "src/__init__.py",
    "src/core/__init__.py": "src/core/__init__.py",
    "src/core/deadline.py": "src/core/deadline.py",
    "src/api/__init__.py": "src/api/__init__.py",
    "src/api/deadline_api.py": "src/api/deadline_api.py",
    "config/deadline_rules.json": "config/deadline_rules.json",
    "config/holidays.json": "config/holidays.json",
    "openapi/deadline.json": "openapi/deadline.json",
}


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    for source, target in FILES.items():
        (OUT / target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / source, OUT / target)
    print(f"Wrote {OUT} ({len(FILES)} files). Deploy it with: func azure functionapp publish <app> --python")


if __name__ == "__main__":
    main()
