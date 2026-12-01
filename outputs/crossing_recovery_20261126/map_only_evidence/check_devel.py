import hashlib
import json
import os
from pathlib import Path
import stat

info = Path(__file__).parent


def scan_devel():
    rows={}
    for p in sorted(Path('devel').rglob('*')):
        if p.is_dir() and not p.is_symlink():
            continue
        if any(x in {'__pycache__','.git'} for x in p.parts) or p.suffix in {'.pyc','.pyo'}:
            continue
        row = {'mode':stat.S_IMODE(p.lstat().st_mode)}
        if p.is_symlink():
            row.update(kind='symlink',target=os.readlink(p))
        elif p.is_file():
            h=hashlib.sha256()
            with p.open('rb') as f:
                for b in iter(lambda:f.read(1<<20),b''):
                    h.update(b)
            row.update(kind='file',bytes=p.stat().st_size,sha256=h.hexdigest())
        else:
            continue
        rows[str(p)]=row
    return rows


def main():
    before=json.loads((info/'before_devel.json').read_text())
    after=scan_devel()
    changed=sorted(k for k in set(before)|set(after) if before.get(k)!=after.get(k))
    allowed=set(json.loads((info/'paths.json').read_text()))
    extra=sorted(set(changed)-allowed)
    summary=dict(total_before=len(before),total_after=len(after),changes=changed,outside_baseline=extra)
    print(json.dumps(summary,indent=2))
    (info/'devel_verify.json').write_text(json.dumps(summary,indent=2)+'\n')
    if extra:
        raise SystemExit(1)


if __name__=='__main__':
    main()
