#!/usr/bin/env python3
"""Independent check of the self-evolution train/validation split.

Reads only the files on disk and the two manifests under configs/splits/ -- it
shares no code with build_evolution_split.py, so it can catch a bug in the
builder. Exit code is non-zero if any check fails. Takes a few minutes: it
scans every train/val/test/orig file of the 15 catalogue tasks.

Usage:  python scripts/verify_evolution_split.py
"""
import json, re, os, collections, yaml, pathlib, sys
D=pathlib.Path("data")
man=yaml.safe_load(open("configs/splits/evolution_v1.yaml")); exc=yaml.safe_load(open("configs/splits/leakage_exclusions_v1.yaml"))
T=[("autolaparo","phase_recognition"),("autolaparo","tool_detection"),("cataracts","tool_detection"),
("cholec80","phase_recognition"),("cholec80-CVS","cvs_assessment"),("cholect50","tool_detection"),
("cholect50","tool_localization"),("cholect50","triplet_detection"),("grasp","phase_recognition"),
("grasp","tool_detection"),("heichole","action_recognition"),("heichole","skill_assessment"),
("multibypass140","phase_recognition"),("pitvis","phase_recognition"),("pitvis","tool_detection")]
CH={"cholec80","cholec80-CVS","cholect50"}
def ids_vids(p):
    """只解析 id 和 video_id, 不做完整 json.loads"""
    ids=set(); vids=set()
    if not os.path.exists(p): return ids, vids
    rid=re.compile(r'"id":\s*"([^"]+)"'); rv=re.compile(r'"video_id":\s*"([^"]+)"')
    for l in open(p):
        if not l.strip(): continue
        ids.add(rid.search(l).group(1)); vids.add(rv.search(l).group(1))
    return ids, vids
def canon(ds,v):
    if ds in CH: return ("chole", int(re.sub(r"\D","",v)))
    return (ds, v)
fails=[]
def check(name, cond, detail=""):
    print(f"  [{'OK' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""), flush=True)
    if not cond: fails.append(name)

print("① 每个任务：记录守恒、无重叠")
tr_ops=collections.defaultdict(set); va_ops=collections.defaultdict(set); te_ops=collections.defaultdict(set)
for ds,t in T:
    oid,_=ids_vids(D/ds/"train"/f"{t}_orig.jsonl"); tid,tv=ids_vids(D/ds/"train"/f"{t}.jsonl")
    vid,vv=ids_vids(D/ds/"val"/f"{t}.jsonl"); _,tev=ids_vids(D/ds/"test"/f"{t}.jsonl")
    check(f"{ds}·{t}: train∪val⊆orig, train∩val=∅", tid<=oid and vid<=oid and not tid&vid,
          f"orig {len(oid)} = train {len(tid)} + val {len(vid)} + 排除 {len(oid)-len(tid)-len(vid)}")
    for v in tv: tr_ops[canon(ds,v)].add(f"{ds}·{t}")
    for v in vv: va_ops[canon(ds,v)].add(f"{ds}·{t}")
    for v in tev: te_ops[canon(ds,v)].add(f"{ds}·{t}")

print("\n② 跨任务、跨数据集：同一台手术不能既在某个 train 又在某个 val / test")
al_clip=lambda k: k[0]=="autolaparo" and str(k[1]).startswith("clip")
tv=[k for k in tr_ops if k in va_ops and not al_clip(k)]
check("train ∩ val 手术 = ∅ (手术级, 全 15 任务)", not tv, str(tv[:5]))
tt=[k for k in tr_ops if k in te_ops and not al_clip(k)]
check("train ∩ test 手术 = ∅ (手术级, 全 15 任务)", not tt, str(tt[:5]))

print("\n③ 排除清单确实生效")
ex_cases={e["case"] for e in exc["exclude_cholec_cases"]}
check("5 个泄漏 case 不在任何 train", not any(("chole",c) in tr_ops for c in ex_cases), str(sorted(ex_cases)))
check("5 个泄漏 case 不在任何 val", not any(("chole",c) in va_ops for c in ex_cases))
check("68 在 train, 不在 val", ("chole",68) in tr_ops and ("chole",68) not in va_ops)
check("70 在 val (三个 cholect50 任务同进同出), 不在 train", ("chole",70) in va_ops and ("chole",70) not in tr_ops, str(sorted(va_ops[("chole",70)])))

print("\n④ autolaparo 的 clip 处理")
c=exc["exclude_autolaparo_task3_clips"]; leak=set(c["block"])|set(c["scattered"])
vclips=set().union(*map(set, man["val_operations"]["autolaparo_task3_clips"]))
_,al_tr=ids_vids(D/"autolaparo/train/tool_detection.jsonl"); _,al_va=ids_vids(D/"autolaparo/val/tool_detection.jsonl"); _,al_te=ids_vids(D/"autolaparo/test/tool_detection.jsonl")
check("24 个 test 泄漏 clip 不在 train 也不在 val", not (leak&al_tr) and not (leak&al_va))
check("41 个 val clip 全在 val, 不在 train", vclips==al_va and not vclips&al_tr, f"val={len(al_va)}, train={len(al_tr)}")
check("train clip 全在官方 train 区间 001-227", all(int(x[4:])<=227 for x in al_tr))
check("test clip 没动 (228-300, 73 个)", al_te=={f"clip{i:03d}" for i in range(228,301)})

print("\n⑤ manifest 与磁盘一致")
vo=man["val_operations"]; cf=vo["cholec_family"]
man_ch={("chole",n) for n in cf["A"]+cf["B"]+cf["C"]}
disk_ch={k for k in va_ops if k[0]=="chole"}
check("cholec 家族 val 手术 = manifest", man_ch==disk_ch, f"{sorted(n for _,n in disk_ch)}")
for ds in ("multibypass140","cataracts","pitvis","heichole","grasp","autolaparo"):
    e=vo[ds]; m=set().union(*map(set,e.values())) if isinstance(e,dict) else set(e)
    d={k[1] for k in va_ops if k[0]==ds and not str(k[1]).startswith("clip")}
    check(f"{ds} val 手术 = manifest", m==d, f"{sorted(d)}")

print("\n⑥ val 题目本身")
miss=0; n=0
for ds,t in T:
    p=D/ds/"val"/f"{t}.jsonl"
    if not p.exists(): continue
    for l in open(p):
        r=json.loads(l)
        for m in r["media"]:
            n+=1; miss+= not (D/m["path"]).exists()
check("val 媒体文件全部存在", miss==0, f"{n} 个路径, 缺 {miss}")

print("\n⑦ 数据本身")
from PIL import Image; import numpy as np, glob, random
random.seed(0); fs=random.sample(glob.glob("data/autolaparo/AutoLaparo_Task1/frames/*/*.png"),40)
m=np.array([np.asarray(Image.open(p).convert("RGB"),dtype=np.float32).reshape(-1,3).mean(0) for p in fs]).mean(0)
check("autolaparo 帧通道正常 (R>B)", m[0]>m[2], f"RGB={m.round(0)}")
check("loader 命名: 15 个 train/<task>.jsonl 与 val/<task>.jsonl 都在", all((D/ds/"train"/f"{t}.jsonl").exists() and (D/ds/"val"/f"{t}.jsonl").exists() for ds,t in T))
print("\n" + ("=== 全部通过 ===" if not fails else f"=== 失败 {len(fails)} 项: {fails} ==="))

sys.exit(1 if fails else 0)
