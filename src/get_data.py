import pathlib
import urllib.request

URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"
out = pathlib.Path("data/ETTh1.csv")
out.parent.mkdir(exist_ok=True)
urllib.request.urlretrieve(URL, out)
print(out, out.stat().st_size, "bytes")