"""VideoMind: fetch benchmark MP4s and labels. No network calls on import."""
from pathlib import Path
import argparse, concurrent.futures, fcntl, hashlib, json, os, re, shutil
import subprocess, tarfile, time, zipfile
import requests

MS = "https://www.modelscope.cn/api/v1/datasets/OmniData/"
HF = "https://hf-mirror.com/datasets/"
PARTS = """
96932538430ba6273b7daee1f3ec2e9676e28b9b5fdfdcb08a291c4eb1386e68
7968ded3e4f77646c0ac2e53702e9938d7183030fec24299b2bce514c8dc1d16
861e4b11d5b181d764e2c1ab26d4fa3901f228d0cd7d56e231c5986603ade186
49250a27e5c3fe91522435bd7b43440039bba8500501918b988fa7749f32fa44
fd2635c1b4c5755896b5676f3e898238933369161ee3e259464448f10a3b8699
d2d1d5fe8725ea4e8a2164c2e696c207879e3daa6c53da942be13a0c4ea56726
fbeb0309ea68b694d782a54b60d93cf540331170e848cf10f2ace4dabdc4a971
84b1ef388ada27a546b446ce067ebc41a00b179844615da2316b0cc9727c7a22
9c982a3d88c0e1de1d5ca03250c5faa587e1f71826a12cd8cd7e9b80c759c2e5
""".split()
LABELS = {
"QVHighlights": [
("moment_detr/data/highlight_train_release.jsonl",3956580,"fd28404187468f57cf99242be2963127dc9b4aef26c7de3cb9469569801f2625"),
("moment_detr/data/highlight_val_release.jsonl",821101,"f668a1eaea156ec5315e14718999cea043a8cf948d3cafbd8e8d655318c3cd02"),
("moment_detr/data/highlight_test_release.jsonl",204566,"0462f0cb582b54913671ba5ebfc325931ffa6d422c60cb72520749fc6d5d05a3")],
"Charades-STA": [
("charades_sta_train.txt",622491,"47ec9b6b488fca753373d9cc29b07a959f7237a922cb29463cd088cd6198e805"),
("charades_sta_test.txt",186686,"fab341679c20b0917173dcffffde367a71113fe63f3a645558cef2ebfbfefb55")]}
ARCHIVES = {
"QVHighlights":[("Agatha7k/QVHighlights/resolve/main/qvhilights_videos_part_a"+s,
16106127360 if s!="i" else 14885769017,sha) for s,sha in zip("abcdefghi",PARTS,strict=True)],
"Charades-STA":[("linxxx3/Charades_v1_480/resolve/main/Charades/Charades_v1_480.zip",16339546533,
"6e8325ffe5d9247dc89cdb507f552927836b24c8565b691dee22e3828a8a73c7")]}


def download(job):
    url, dest, size, digest = job
    partial = dest.with_name(dest.name+".part")
    path = dest if dest.exists() else partial
    for attempt in range(12):
        offset = path.stat().st_size if path.exists() else 0
        if offset == size:
            with path.open("rb") as src:
                if hashlib.file_digest(src,"sha256").hexdigest() == digest:
                    if path == partial:
                        path.replace(dest)
                    print("SHA256 OK", dest.name)
                    return dest
            if path == dest:
                raise ValueError(f"Existing file checksum mismatch: {dest}")
            path.rename(path.with_suffix(f".bad-{time.time_ns()}"))
            print("Checksum mismatch. Retrying", dest.name)
            continue
        if path == dest or offset > size:
            raise ValueError(f"Unexpected file size: {path}")
        try:
            headers = {"Accept-Encoding":"identity"}
            if size > 100000000:
                headers["Range"] = f"bytes={offset}-{size-1}"
            else:
                offset = 0
            print("GET", dest.name, offset, "/", size)
            with requests.get(url, headers=headers, stream=True, timeout=(20,100)) as r:
                r.raise_for_status()
                if r.status_code == 206:
                    if not r.headers.get("Content-Range","").startswith(f"bytes {offset}-"):
                        raise requests.RequestException("Unexpected range")
                elif offset:
                    raise requests.RequestException("Resume unavailable")
                count, report = offset, time.monotonic()
                with path.open("ab" if offset else "wb") as out:
                    for chunk in r.iter_content(1024*1024):
                        out.write(chunk)
                        count += len(chunk)
                        if time.monotonic()-report >= 30:
                            print(dest.name, f"{count/size:.2%}", count, "/", size)
                            report = time.monotonic()
        except requests.RequestException as e:
            print("Retry", dest.name, type(e).__name__,getattr(e.response,"status_code",None))
            time.sleep(min(60, 4*(attempt+1)))
    raise RuntimeError(f"Retries exhausted: {dest}. Run the same command again.")

def extract(parts, target):
    def save(name, size, src):
        name = Path(name).name
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+\.mp4",name) or name.startswith("."):
            return
        out = target/name
        if out.exists() and out.stat().st_size == size:
            return
        temp = out.with_suffix(".mp4.partial")
        with temp.open("wb") as dst:
            shutil.copyfileobj(src,dst,1024*1024)
        if temp.stat().st_size != size or not size:
            raise ValueError(name)
        temp.replace(out)

    print("Extracting MP4s to",target)
    if parts[0].suffix == ".zip":
        with zipfile.ZipFile(parts[0]) as z:
            for info in z.infolist():
                if info.filename.endswith(".mp4"):
                    with z.open(info) as src:
                        save(info.filename,info.file_size,src)
    else:
        with subprocess.Popen(["cat",*parts], stdout=subprocess.PIPE) as proc:
            with tarfile.open(fileobj=proc.stdout,mode="r|gz",bufsize=256*1024) as tar:
                for info in tar:
                    if info.isfile() and info.name.endswith(".mp4"):
                        with tar.extractfile(info) as src:
                            save(info.name,info.size,src)
            while proc.stdout.read(1024*1024):
                pass
            if proc.wait():
                raise RuntimeError("Could not read all archive parts")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset",choices=list(LABELS))
    ap.add_argument("--plan",action="store_true")
    args=ap.parse_args()
    ds=args.dataset
    root=Path(__file__).resolve().parents[1]/"data"/ds
    ann,pack,vid=(root/k for k in ("annotations","archives","videos"))
    labels=[(MS+ds+"/repo?Revision=master&FilePath=raw/"+k,ann/Path(k).name,n,h)
            for k,n,h in LABELS[ds]]
    jobs=[(HF+k,pack/Path(k).name,n,h) for k,n,h in ARCHIVES[ds]]
    print(ds,len(labels),"labels,",len(jobs),"archives,",sum(j[2] for j in jobs),"bytes")
    if args.plan:
        return
    for d in [ann,pack,vid]:
        d.mkdir(parents=True,exist_ok=True)
    with (root/".download.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ids=set()
        for job in labels:
            p=download(job)
            for line in p.read_text(encoding="utf8").splitlines():
                ids.add(json.loads(line)["vid"] if p.suffix==".jsonl" else line.split()[0])
        print("Unique annotated IDs",len(ids))
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            parts=list(pool.map(download,jobs))
        extract(parts,vid)
        present={p.stem for p in vid.glob("*.mp4") if p.stat().st_size}
        missing=ids-present
        (root/"missing_ids.txt").write_text("".join(x+"\n" for x in sorted(missing)))
        print("MP4s",len(present),"matched",len(ids)-len(missing),"/",len(ids))
        if missing:
            raise RuntimeError(f"Missing {len(missing)} IDs; see {root}/missing_ids.txt")
        print("DONE",ds)


if __name__=="__main__":
    main()
