"""
Download the Euro NCAP protocol PDFs used by data/testset_euroncap.json.

The PDFs are not committed (Euro NCAP copyright; *.pdf is gitignored), so this fetches
the exact versions the testset's page labels were written against, from Euro NCAP's CDN.

Usage:
    python scripts/download_euroncap.py            # into data/raw_papers
    python scripts/download_euroncap.py --dest some/dir
"""
import argparse
import sys
import time
import urllib.request
from pathlib import Path

CDN = "https://cdn.euroncap.com/"
PROTOCOLS = {
    "EuroNCAP_Overall_Rating_v9.0.1.pdf": "cars/assets/euro_ncap_assessment_protocol_overall_rating_v901_219ee7e72b.pdf",
    "EuroNCAP_SA_Collision_Avoidance_Assessment_v10.4.1.pdf": "cars/assets/euro_ncap_assessment_protocol_sa_collision_avoidance_v1041_fafe1dd418.pdf",
    "EuroNCAP_VRU_Assessment_v11.4.pdf": "cars/assets/euro_ncap_assessment_protocol_vru_v114_f7ec79190c.pdf",
    "EuroNCAP_COP_Assessment_v6.4.1.pdf": "cars/assets/euro_ncap_assessment_protocol_cop_v641_0285059d82.pdf",
    "EuroNCAP_Far_Side_Test_Assessment_v1.0.pdf": "cars/assets/euro_ncap_far_side_test_and_assessment_protocol_v10_e0b25e5141.pdf",
    "EuroNCAP_AEB_C2C_Test_Protocol_v4.3.1.pdf": "cars/assets/euro_ncap_aeb_c2c_test_protocol_v431_532926aad1.pdf",
    "EuroNCAP_AEB_LSS_VRU_Test_Protocol_v4.5.1.pdf": "cars/assets/euro_ncap_aeb_lss_vru_test_protocol_v451_cb0d5dfd0a.pdf",
}


def fetch(url: str, dest: Path, attempts: int = 3) -> None:
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                data = resp.read()
            if not data.startswith(b"%PDF"):
                raise ValueError("response is not a PDF")
            dest.write_bytes(data)
            return
        except Exception as exc:  # the CDN occasionally drops connections; retry
            if attempt == attempts:
                raise
            print(f"  retry {attempt} for {dest.name}: {exc}")
            time.sleep(2 * attempt)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="data/raw_papers")
    args = ap.parse_args()
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    failed = []
    for name, path in PROTOCOLS.items():
        target = dest / name
        if target.exists():
            print(f"skip  {name} (already present)")
            continue
        try:
            fetch(CDN + path, target)
            print(f"ok    {name}")
        except Exception as exc:
            failed.append(name)
            print(f"FAIL  {name}: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
