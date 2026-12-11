"""Read-only: spot (preemptible) core and RAM prices from the Cloud Billing Catalog for EU regions.
Same API and auth as mri-face-avatar-benchmark/gcp/prices.py, but usageType Preemptible. Usage: python spot_prices.py OUT_JSON"""
import json, os, subprocess, sys, urllib.request

GCLOUD = os.path.expandvars(r"%LOCALAPPDATA%\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd")
API = "https://cloudbilling.googleapis.com/v1"
REGIONS = ["europe-west1", "europe-west4", "europe-west3", "europe-north1", "europe-southwest1",
           "europe-central2", "europe-west8", "europe-west9", "europe-north2"]
FAMILIES = ["C2D AMD Instance", "N2D AMD Instance", "E2 Instance", "N2 Instance", "C3D Instance", "T2D AMD Instance", "C4D Instance"]


def get(url, token):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}",
                                               "x-goog-user-project": "emerald-griffin-454009-v3"})
    return json.load(urllib.request.urlopen(req))


def main():
    token = subprocess.run([GCLOUD, "auth", "print-access-token"], capture_output=True, text=True).stdout.strip()
    svc = next(s["name"] for s in get(f"{API}/services?pageSize=5000", token)["services"] if s["displayName"] == "Compute Engine")
    out, page = [], ""
    while True:
        d = get(f"{API}/{svc}/skus?pageSize=5000&currencyCode=USD" + (f"&pageToken={page}" if page else ""), token)
        for sku in d.get("skus", []):
            if sku["category"].get("usageType") != "Preemptible":
                continue
            desc = sku["description"]
            fam = next((f for f in FAMILIES if f" {f} " in f" {desc} " or desc.startswith(f"Spot Preemptible {f}")), None)
            if not fam or not any(w in desc for w in (" Core ", " Ram ")) or "Custom" in desc or "Sole Tenancy" in desc:
                continue
            for r in sku.get("serviceRegions", []):
                if r in REGIONS:
                    pe = sku["pricingInfo"][0]["pricingExpression"]["tieredRates"][-1]["unitPrice"]
                    out.append({"region": r, "family": fam, "kind": "core" if " Core " in desc else "ram",
                                "usd_per_h": int(pe.get("units", 0)) + pe.get("nanos", 0) / 1e9, "description": desc})
        page = d.get("nextPageToken")
        if not page:
            break
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    print(len(out), "rows")


if __name__ == "__main__":
    main()
