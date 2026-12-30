"""Initial editable IPA→OpenXR mapping. Values are art-directed, not measured."""
import bisect

def bilateral(stem,value):
    return {stem+"_l":value,stem+"_r":value}
def funnel(value):
    return {"lip_funneler_"+p:value for p in ("lb","lt","rb","rt")}

def pose_for_phone(phone):
    if not phone or phone.startswith("("): return {}
    if phone.startswith(("ts","tɕ","ʈʂ","ʂ","ɕ","ʐ","ɻ")):
        return {"jaw_drop":.18,**funnel(.28),**bilateral("lip_stretcher",.2)}
    if phone[0] in "yɥʏ":
        return {"jaw_drop":.22,**bilateral("lip_pucker",.65),**funnel(.31)}
    # IPA and Kokoro v1.1 Zhuyin/custom final classes, rather than audio amplitude, distinguishes closed, rounded and open lips.
    if phone[0] in "bmpㄅㄆㄇ":
        return {"jaw_drop":.02,**bilateral("lip_pressor",.6),"lips_toward":0.}
    if phone[0] in "fvㄈ":
        return {"jaw_drop":.12,"lip_suck_lb":.58,"lip_suck_rb":.58}
    if phone[0] in "uʊoɔwㄛㄡㄨㄩ我用又中文瓮为云月":
        return {"jaw_drop":.25,**bilateral("lip_pucker",.7),**funnel(.32)}
    if phone[0] in "aɑæɒㄚㄠㄢㄤ压言阳要穵外万王元":
        return {"jaw_drop":.67,**bilateral("lip_stretcher",.13)}
    if phone[0] in "iɪeɛㄧㄝㄞㄟ阴应十ㄭ":
        return {"jaw_drop":.25,**bilateral("lip_stretcher",.62)}
    if phone[0] in "ʃʒㄓㄔㄕㄖ":
        return {"jaw_drop":.20,**funnel(.40),**bilateral("lip_pucker",.3)}
    if phone[0] in "nɲŋltɹdㄉㄊㄋㄌ":
        return {"jaw_drop":.2,"tongue_up":.25}
    if phone[0] in "szㄗㄘㄙ":
        return {"jaw_drop":.13,**bilateral("lip_stretcher",.25)}
    if phone[0] in "əɜʌɐㄜㄣㄥㄦ":
        return {"jaw_drop":.42}
    return {"jaw_drop":.15}

def frame_pose(events,t,blend=.035):
    """Evaluate a cue on the same seconds axis as the generated audio."""
    if not events: return {}
    positions=[e["ms"]/1000 for e in events]
    i=bisect.bisect_right(positions,t)-1
    if i<0: return {}
    current=pose_for_phone(events[i]["phone"])
    if i+1>=len(events):return current
    boundary=positions[i+1]
    # Hold bilabial closures through most of the aligned segment; release
    # only near the boundary, rather than visually opening halfway through.
    def closed(phone):
        return bool(phone) and phone[0] in "bmpㄅㄆㄇ"
    if closed(events[i]["phone"]) and not closed(events[i+1]["phone"]):
        blend=min(blend,.01)
    if blend<=0 or t<boundary-blend:return current
    weight=min(1,max(0,(t-boundary+blend)/blend))
    nxt=pose_for_phone(events[i+1]["phone"])
    return {k:(1-weight)*current.get(k,0)+weight*nxt.get(k,0) for k in current.keys()|nxt.keys()}
