"""Fetch the PhiUSIIL Phishing URL dataset (UCI id 967, CC BY 4.0) into data/."""

import io
import pathlib
import urllib.request
import zipfile

URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
OUT = pathlib.Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    target = OUT / "PhiUSIIL_Phishing_URL_Dataset.csv"
    if target.exists():
        print(f"already have {target}")
        return
    print(f"downloading {URL}")
    with urllib.request.urlopen(URL) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    archive.extractall(OUT)
    print(f"saved {target}")


if __name__ == "__main__":
    main()
