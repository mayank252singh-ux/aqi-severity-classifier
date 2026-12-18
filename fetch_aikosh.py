import os
import aikosh

# Set your key in terminal:
#   Windows (PowerShell): $env:AIKOSH_API_KEY="your-key"
#   macOS / Linux:        export AIKOSH_API_KEY="your-key"
api_key = os.environ.get("AIKOSH_API_KEY")
if not api_key:
    raise SystemExit(
        "AIKOSH_API_KEY is not set. Set it first, e.g. in PowerShell:\n"
        '  $env:AIKOSH_API_KEY="your-key"\n'
        "  python fetch_aikosh.py"
    )

aikosh.set_api_key(api_key)

results = aikosh.list_directory(
    "dataset",
    filters={
        "keyword": "Real time Air Quality Index",
        "fileFormat": ["csv"],
        "page": 1,
        "size": 5,
    },
)
print(results)
