import json, sys
f = sys.argv[1]
print(f"{'tag':18s} {'ort':6s} thr B  pfx  n  prefill  ms/tok  tok/it  total/it  load  peakRSS peakProc finalProc err")
for l in open(f):
    r = json.loads(l)
    print(f"{str(r.get('tag')):18s} {r.get('ortVer',''):6s} {r.get('threads','')!s:3s} {r.get('batch','')!s:2s} {int(bool(r.get('prefix')))!s:3s} {r.get('n','')!s:3s} {r.get('prefillMsMean','')!s:8s} {r.get('msPerTok','')!s:7s} {r.get('tokPerItem','')!s:7s} {r.get('totalMsPerItem','')!s:9s} {r.get('loadMs','')!s:5s} {r.get('peakRssMB','')!s:7s} {r.get('peakProcMB','')!s:8s} {r.get('finalProcMB','')!s:9s} {r.get('error','') or ''}")
