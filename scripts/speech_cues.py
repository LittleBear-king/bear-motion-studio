"""Generate a synthetic, non-cloned voice and engine-native phoneme timestamps."""
import argparse
import ctypes as C
import ctypes.util
import json
from pathlib import Path
import wave

class EventID(C.Union):
    _fields_=[("number",C.c_int),("name",C.c_void_p),("string",C.c_char*8)]

class Event(C.Structure):
    _fields_=[("type",C.c_int),("unique_identifier",C.c_uint),("text_position",C.c_int),("length",C.c_int),("audio_position",C.c_int),("sample",C.c_int),("user_data",C.c_void_p),("id",EventID)]

Callback=C.CFUNCTYPE(C.c_int,C.POINTER(C.c_short),C.c_int,C.POINTER(Event))

def synthesize(text,voice,dest):
    name=ctypes.util.find_library("espeak-ng")
    if not name: raise RuntimeError("Install eSpeak NG runtime library")
    lib=C.CDLL(name)
    lib.espeak_Initialize.argtypes=[C.c_int,C.c_int,C.c_char_p,C.c_int]
    lib.espeak_Initialize.restype=C.c_int
    lib.espeak_SetSynthCallback.argtypes=[Callback]
    lib.espeak_SetVoiceByName.argtypes=[C.c_char_p]
    lib.espeak_Synth.argtypes=[C.c_char_p,C.c_size_t,C.c_uint,C.c_int,C.c_uint,C.c_uint,C.POINTER(C.c_uint),C.c_void_p]
    chunks,events=[],[]
    @Callback
    def cb(wav,n,records):
        if n>0 and wav: chunks.append(C.string_at(wav,n*2))
        if records:
            for i in range(2048):
                e=records[i]
                if e.type==0: break
                if e.type==7:
                    events.append({"ms":e.audio_position,"phone":e.id.string.decode("utf-8",errors="replace")})
        return 0
    rate=lib.espeak_Initialize(2,0,None,0x8003)
    if rate<=0: raise RuntimeError("Unable to initialize eSpeak NG")
    try:
        lib.espeak_SetSynthCallback(cb)
        if lib.espeak_SetVoiceByName(voice.encode()): raise RuntimeError("Voice unavailable")
        data=text.encode("utf-8")+b"\0"
        result=lib.espeak_Synth(data,len(data),0,1,0,1,None,None)
        if result: raise RuntimeError(f"Speech synthesis failed: {result}")
    finally: lib.espeak_Terminate()
    pcm=b"".join(chunks)
    if len(pcm)<2 or not events: raise RuntimeError("Speech or phoneme events empty")
    duration=len(pcm)/2/rate
    # Event timestamps come from the synthesizer that produced these exact PCM samples.
    events=sorted(events,key=lambda e:e["ms"])
    if any(e["ms"]<0 or e["ms"]>duration*1000+30 for e in events): raise RuntimeError("Event beyond audio")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(dest.with_suffix(".wav")),"wb") as f:
        f.setnchannels(1);f.setsampwidth(2);f.setframerate(rate);f.writeframes(pcm)
    report={"text":text,"voice":voice,"sample_rate":rate,"duration":duration,"provenance":"eSpeak NG generated PCM + native phoneme events, not inferred alignment of external audio","events":events}
    dest.with_suffix(".json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--text",default="Bear Motion Studio. We turn ideas into animation.")
    p.add_argument("--voice",default="en-us")
    p.add_argument("--dest",type=Path,default=Path("output/speech"))
    a=p.parse_args()
    r=synthesize(a.text,a.voice,a.dest)
    print(json.dumps(r,ensure_ascii=False))
