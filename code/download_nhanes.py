"""Download NHANES 2011-2014 wearable accelerometer (Physical Activity Monitor) +
demographics + health-outcome questionnaires.

Public CDC/NCHS data, no credentialing required.
"""
import os, urllib.request, sys

BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{yr}/DataFiles/{f}.xpt"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data/nhanes")
os.makedirs(OUT, exist_ok=True)

CYCLES = {"2011": "G", "2013": "H"}
FILES = ["PAXDAY", "PAXHD", "DEMO", "PFQ", "MCQ", "BMX", "DIQ", "BPQ", "SMQ"]

def main():
    for yr, suf in CYCLES.items():
        for base in FILES:
            name = f"{base}_{suf}"
            url = BASE.format(yr=yr, f=name)
            dest = os.path.join(OUT, name + ".xpt")
            if os.path.exists(dest) and os.path.getsize(dest) > 1000:
                print("skip", name); continue
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as fh:
                    fh.write(r.read())
                print("ok", name, os.path.getsize(dest))
            except Exception as e:
                print("ERR", name, repr(e)[:150])

if __name__ == "__main__":
    main()
