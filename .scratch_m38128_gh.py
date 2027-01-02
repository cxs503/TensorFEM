import json, urllib.request

def gh(path):
    r = urllib.request.Request("https://api.github.com" + path,
                                headers={"Accept": "application/vnd.github+json",
                                         "User-Agent": "tp-agent"})
    try:
        with urllib.request.urlopen(r) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")

s, d = gh("/repos/cxs503/TensorFEM/pulls?state=all&per_page=100&sort=created&direction=desc")
print("PR list status:", s)
if isinstance(d, list):
    for pr in d:
        head = pr.get("head", {}).get("ref", "")
        if any(k in head for k in ("m38127", "m38128", "1277")) or pr["number"] in (1277,):
            print(pr["number"], pr["state"], pr["merged_at"], head, "|", pr["title"][:80])
    print("--- recent 15 ---")
    for pr in d[:15]:
        print(pr["number"], pr["state"], pr["merged_at"], pr["head"]["ref"], "|", pr["title"][:70])
else:
    print(d)
