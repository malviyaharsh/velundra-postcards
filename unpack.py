"""Rebuild the images from a saved job log: python unpack.py FOLDER (the folder that holds job.log)."""
import base64, hashlib, os, re, sys
D = sys.argv[1]; parts, want = {}, {}
for l in open(os.path.join(D, "job.log"), encoding="utf8", errors="replace"):
    if m := re.search(r"IMG (\w+) (\d+) (\w{16})", l): want[m[1]] = (int(m[2]), m[3])
    elif m := re.search(r"PART (\w+) (\d+) (\S+)", l): parts.setdefault(m[1], {})[int(m[2])] = m[3]
for n, (k, h) in want.items():
    p = parts.get(n, {}); miss = [i for i in range(k) if i not in p]
    if miss: print(n, "MISSING", miss); continue
    raw = base64.b64decode("".join(p[i] for i in range(k)))
    ok = hashlib.sha256(raw).hexdigest()[:16] == h
    if ok: open(os.path.join(D, n + ".webp"), "wb").write(raw)
    print(n, len(raw) // 1024, "KB", "ok" if ok else "BAD")
