from pathlib import Path
import csv, re, datetime as dt, math
from zoneinfo import ZoneInfo

zone=ZoneInfo('Asia/Hong_Kong')
root=Path('horizon');old=Path('/opt/vla-runtime')
first=dt.datetime.fromisoformat('2026-12-12T12:10:00+08:00')
now=dt.datetime.now(zone)
rows=[]
paths=sorted(old.glob('queue_[0-9][0-9]*.log'))+list(Path('.').glob('*.log'))
for d in ('native','teacher','pcsd','pcsd/segment'):paths.extend(Path(d).glob('*.log'))
paths+=list(root.glob('*/launch*.log'))
for f in paths:
    text=f.read_text(errors='replace');stamp=r'^([0-9-]+T[0-9:]+\+08:00) '
    selected=re.findall(stamp+r'selected GPU (\d+)',text,re.M)
    if not selected:continue
    assert len({g for t,g in selected})==1,f
    t,g=selected[0];start=dt.datetime.fromisoformat(t)
    end=re.findall(stamp+r'(?:done|exit=)',text,re.M)
    source='exit' if end else 'last_write'
    stop=dt.datetime.fromisoformat(end[-1]) if end else dt.datetime.fromtimestamp(f.stat().st_mtime,zone)
    if f.is_relative_to(root) and not end:
        pid=re.search(r'pid=(\d+)',text)
        if pid and Path('/proc',pid[1]).exists():stop=now;source='live'
    rows.append(dict(log=str(f),card=g,start=start.isoformat(),end=stop.isoformat(),seconds=math.ceil((stop-start).total_seconds()),source=source))
rows.sort(key=lambda r:r['start'])
last={}
for r in rows:
    a,b=map(dt.datetime.fromisoformat,(r['start'],r['end']))
    assert a<=b
    card=r['card'];prior=last.get(card,a)
    r['unique_seconds']=max(0.,(b-max(a,prior)).total_seconds())
    last[card]=max(b,prior)
with (root/'ledger.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for old_run in (True,False):
    rr=[r for r in rows if r['log'].startswith('/')==old_run];print('previous' if old_run else 'current',len(rr),sum(r['unique_seconds'] for r in rr))
print('unclosed',[(r['log'],r['seconds']) for r in rows if r['source']!='exit'])
print('as of',now.isoformat(),'union',sum(r['unique_seconds'] for r in rows),'wall envelope',math.ceil((now-first).total_seconds()))
