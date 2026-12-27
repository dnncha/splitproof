import hashlib
import io
import json
import urllib.request
import zipfile
from collections import Counter

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"


def fetch():
    with urllib.request.urlopen(URL, timeout=90) as response:
        payload = response.read()
    archive = zipfile.ZipFile(io.BytesIO(payload))
    if "UCI HAR Dataset.zip" in archive.namelist():
        archive = zipfile.ZipFile(io.BytesIO(archive.read("UCI HAR Dataset.zip")))
    counts = Counter()
    for part in ("train", "test"):
        def values(name, part=part):
            return archive.read(f"UCI HAR Dataset/{part}/{name}_{part}.txt").decode().split()

        counts.update(zip(values("subject"), values("y"), strict=True))
    assert len(counts) == 180 and counts.total() == 10299
    print(json.dumps({"sha256": hashlib.sha256(payload).hexdigest(),
                      "counts": [[counts[str(i), str(j)] for j in range(1, 7)] for i in range(1, 31)]}))


if __name__ == "__main__":
    fetch()
