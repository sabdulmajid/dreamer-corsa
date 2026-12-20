"""Count faster V2 LC26 times without sending our data to the public board."""
import argparse
from datetime import datetime, timezone
import json
from leaderboard import board

def compare(times):
    if not times or min(times)<70000:
        raise ValueError('Expect one or more lap times in milliseconds')
    records=[]
    sources=[]
    size=None
    for offset in range(0,500,100):
        url,total,rows=board(538, True, offset,100)
        if size is None:
            size=total
        if size!=total:
            raise RuntimeError('Leaderboard changed during the read')
        sources.append(url)
        records.extend(row['lapTimeMs'] for row in rows)
        if records!=sorted(records):
            raise RuntimeError('Expected ascending times')
        if records[-1]>max(times):
            break
    if records[-1]<=max(times):
        raise ValueError('Time exceeds the fast end of the sampled board')
    summary=[]
    for t in times:
        n=sum(x<t for x in records)
        ties=records.count(t)
        summary.append(dict(local_ms=t,faster=n,equal=ties,slower=size-n-ties,
            nearest_faster_ms=records[n-1] if n else None,nearest_slower_ms=records[n+ties],
            slower_percent=round(100*(size-n-ties)/size,2)))
    return dict(checked_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
        conditions='RISE Short, LC26, revision 538, semi-pro, full realism, dry',
        basis='One best lap per driver. Local times were never uploaded.',
        drivers=size,record_ms=records[0],comparisons=summary,sources=sources)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lap_ms',type=int,nargs='+')
    print(json.dumps(compare(parser.parse_args().lap_ms),indent=2))
