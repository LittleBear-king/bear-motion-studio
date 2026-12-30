"""Local neural TTS and token-duration cues for Mandarin animation.
Predicted token times are approximate, not ground-truth acoustic alignment.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from kokoro import KModel, KPipeline
from huggingface_hub import hf_hub_download
import hashlib

REPO="hexgrad/Kokoro-82M-v1.1-zh"
SHA="b1d8410fa44dfb5c15471fd6c4225ea6b4e9ac7fa03c98e8bea47a9928476e2b"

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--text",default="你好，我是熊宝。我们一起探索具身智能。")
    p.add_argument("--voice",default="zm_010")
    p.add_argument("--dest",type=Path,default=Path("output/kokoro"))
    a=p.parse_args()
    model_path=Path(hf_hub_download(repo_id=REPO,filename="kokoro-v1_1-zh.pth"))
    with model_path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA:raise RuntimeError("Unexpected model checksum")
    model=KModel(repo_id=REPO,model=str(model_path)).to("cpu").eval()
    if any(c.isascii() and c.isalpha() for c in a.text):raise ValueError("This adapter handles Mandarin text, not mixed English")
    pipe=KPipeline(lang_code="z",repo_id=REPO,model=model,en_callable=None)
    audio=[];events=[];offset=0;diagnostics=[]
    for result in pipe(a.text,voice=a.voice,speed=1.0):
        data=result.output
        pcm=np.asarray(data.audio,dtype=np.float32)
        dur=np.asarray(data.pred_dur,dtype=np.int64).reshape(-1)
        tokens=[ch for ch in result.phonemes if ch in model.vocab]
        if len(dur)!=len(tokens)+2:raise RuntimeError(f"Token timing mismatch: {len(dur)} != {len(tokens)+2}")
        seconds=len(pcm)/24000
        predicted=float(dur.sum())/40
        if abs(seconds-predicted)>.15:raise RuntimeError(f"Predicted and audio time disagree {predicted} {seconds}")
        t=float(dur[0])/40;last=""
        for ch,frames in zip(tokens,dur[1:-1]):
            # Preserve actual duration while treating punctuation, stress and tone separately.
            if ch in "ˈˌːˑʰʼ˥˦˧˨˩12345↓↗↘→/": phone=last
            elif ch in " ,.!?:;，。！？、：": phone=""
            else:phone=ch
            events.append({"ms":round((offset+t)*1000),"phone":phone})
            last=phone
            t+=float(frames)/40
        offset+=seconds
        events.append({"ms":round(offset*1000),"phone":""})
        audio.append(pcm)
        diagnostics.append({"phonemes":result.phonemes,"duration":seconds,"prediction":predicted,"tokens":len(tokens),"difference_ms":1000*(seconds-predicted)})
    if not audio:raise RuntimeError("No synthesized speech")
    a.dest.parent.mkdir(parents=True,exist_ok=True)
    wave=np.concatenate(audio);sf.write(a.dest.with_suffix(".wav"),wave,24000,subtype="PCM_16")
    report={"text":a.text,"voice":a.voice,"sample_rate":24000,"duration":len(wave)/24000,"events":events,"diagnostics":diagnostics,"provenance":"Kokoro v1.1-zh model-predicted durations on generated audio; approximate token spans, not forced alignment","model_sha256":SHA}
    a.dest.with_suffix(".json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(report,ensure_ascii=False))
if __name__=="__main__":main()
