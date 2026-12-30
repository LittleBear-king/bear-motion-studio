"""Convert a single long Praat TextGrid phone tier and exact PCM WAV to cues.

This does not perform forced alignment. It consumes a local result from MFA
or another independent aligner, preserving timing and original phone labels.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import wave

def read_phone_intervals(text, tier_name="phones"):
    selected=[]
    for block in re.split(r"(?m)^\s*item\s*\[\d+\]\s*:\s*$",text)[1:]:
        name=re.search(r'(?m)^\s*name\s*=\s*"((?:[^"]|"")*)"\s*$',block)
        if name and name.group(1).replace('""','"')==tier_name:
            selected.append(block)
    if len(selected)!=1:raise ValueError(f"Expected exactly one tier named {tier_name!r}")
    matches=re.findall(r'(?m)^\s*intervals\s*\[\d+\]\s*:\s*\n\s*xmin\s*=\s*(\S+)\s*\n\s*xmax\s*=\s*(\S+)\s*\n\s*text\s*=\s*"((?:[^"]|"")*)"\s*$', selected[0])
    if not matches:raise ValueError("Expected long TextGrid interval tier; choose long_textgrid output")
    return [(float(a),float(b),v.replace('""','"')) for a,b,v in matches]

def intervals_to_events(intervals,duration):
    if not math.isfinite(duration) or duration<=0:raise ValueError("Invalid audio duration")
    previous=0.;events=[]
    def add(seconds,label):
        ms=round(seconds*1000)
        if events and events[-1]["ms"]==ms:
            events.pop()
        events.append({"ms":ms,"phone":label})
    for start,end,label in intervals:
        if not all(map(math.isfinite,(start,end))) or start<0 or start<previous-1e-6 or end<=start or end>duration+.005:
            raise ValueError(f"Invalid/overlapping interval: {start}, {end}, {label}")
        end=min(end,duration)
        if end<=start:raise ValueError("Interval outside PCM")
        if start>previous+1e-6:add(previous,"")
        normalized="" if label.strip().lower() in {"","sil","sp","spn","<eps>"} else label.strip()
        add(start,normalized);previous=end
    add(previous,"")
    return events

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--audio",type=Path,required=True)
    p.add_argument("--textgrid",type=Path,required=True)
    p.add_argument("--tier",default="phones")
    p.add_argument("--dest",type=Path,required=True)
    a=p.parse_args()
    with wave.open(str(a.audio),"rb") as w:
        total=w.getnframes();rate=w.getframerate();duration=total/rate
    intervals=read_phone_intervals(a.textgrid.read_text(encoding="utf-8-sig"),a.tier)
    events=intervals_to_events(intervals,duration)
    if not any(e["phone"] for e in events):raise ValueError("No aligned phonemes")
    out={"sample_rate":rate,"duration":duration,"audio_sha256":hashlib.sha256(a.audio.read_bytes()).hexdigest(),
         "events":events,"phone_intervals":intervals,"timing_source":"external long TextGrid; not verified ground truth"}
    a.dest.parent.mkdir(parents=True,exist_ok=True);a.dest.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
    print(f"{len(intervals)} aligned intervals, {duration:.3f}s, {len(events)} transition events")
if __name__=="__main__":main()
