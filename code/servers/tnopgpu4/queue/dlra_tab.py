import json,glob,numpy as np,os,sys
pat=sys.argv[1] if len(sys.argv)>1 else "ts_obl_d2"
def L(t):
    d=json.load(open(t+".json")); return d,{round(x["t"],6):x for x in d["steps"]}
for f in sorted(glob.glob(pat+"_dlra_*.json"), key=lambda s:(int(s.split("_N")[1].split("_")[0]), int(s.split("_r")[1].split("_")[0].split(".")[0]), s))+sorted(glob.glob(pat+"_spec_*.json")):
    t=f[:-5]; d,a=L(t); e=np.array([x["ee"] for x in d["steps"]]); tt=np.array([x["t"] for x in d["steps"]])
    er={int(k):round(v["err_ref"],4) for k,v in a.items() if "err_ref" in v and k in (30,40,50)}
    ob=lambda T: (np.mean([np.hypot(*a[T]["modes"][2]),np.hypot(*a[T]["modes"][4])]) if d["d"]==2 else np.mean([np.hypot(*a[T]["modes"][3]),np.hypot(*a[T]["modes"][4])])) if T in a else float("nan")
    g=lambda T: a.get(T,{}).get("ee",float("nan"))
    print("%-30s t %5.1f max %7.1f e40 %6.1f e50 %6.1f e100 %6.1f e150 %5.1f ob100 %.1e s/step %.3f GB %.2f par %.3g err %s l2drift %.1e"%(t[len(pat)+1:],tt.max(),e.max(),g(40),g(50),g(100),g(150),ob(100),np.median(d["sec"]),max(d["peak_GB"]),d.get("params",float(d["N"])**d["D"]),er, d["steps"][-1]["l2"]/d["steps"][0]["l2"]-1))
