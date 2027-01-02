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

s, d = gh("/repos/cxs503/TensorFEM/pulls/1604")
print("PR 1604:", s)
if s == 200:
    print("state:", d["state"], "merged:", d["merged"], "merged_at:", d["merged_at"])
    print("closed_at:", d["closed_at"])
    print("body:")
    print((d.get("body") or "")[:4000])
s, c = gh("/repos/cxs503/TensorFEM/issues/1604/comments?per_page=50")
print("\n--- issue comments:", s, len(c) if isinstance(c, list) else c)
if isinstance(c, list):
    for cm in c:
        print("==", cm["user"]["login"], cm["created_at"])
        print(cm["body"][:1500])
s, r = gh("/repos/cxs503/TensorFEM/issues/1604/comments?per_page=50")
s, rc = gh("/repos/cxs503/TensorFEM/pulls/1604/reviews?per_page=50")
print("\n--- reviews:", s)
if isinstance(rc, list):
    for rv in rc:
        print("==", rv["user"]["login"], rv["state"], rv["submitted_at"])
        print((rv.get("body") or "")[:1500])
