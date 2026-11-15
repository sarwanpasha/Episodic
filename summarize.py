import json, glob, os, math, statistics as st
V='vldb/v2_'
def L(n):
    try: return json.load(open(V+n+'.json'))
    except Exception as e: return []
def wil(p,n,z=1.96):
    d=1+z*z/n; c=p+z*z/(2*n); r=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)); return (c-r)/d,(c+r)/d
print('== LATENCY TABLE 9M (3 runs: mean p50 [min-max], p99 mean, qps1, qps8, recall)')
for k in ['exact','sh64','sh256','sh1024','pq32','pq64','ivf','hnsw']:
    rs=[r for i in (1,2,3) for r in L('lat_%s_r%d'%(k,i)) if 'error' not in r]
    if not rs: print(k,'MISSING'); continue
    p=[r['lat_ms_p50'] for r in rs]; q=[r['lat_ms_p99'] for r in rs]
    print('%-22s n=%d B/ev %8.1f ratio %.5f p50 %9.3f [%9.3f-%9.3f] p99 %9.3f qps1 %8.1f qps8 %8.1f rec %.3f rss %dGB build %ds'%(rs[0]['name'],len(rs),rs[0]['serialized_B_per_event'],rs[0]['serialized_over_predicted'],st.mean(p),min(p),max(p),st.mean(q),st.mean([r['qps_1thread'] for r in rs]),st.mean([r['qps_nthread'] for r in rs]),rs[0]['recall_at_k'],rs[0]['peak_rss_MB']/1024,rs[0]['build_s']))
print('== SWEEPS / BASELINES')
for n in ['hnsw_ef16','hnsw_ef32','hnsw_ef128','hnsw_ef256','hnsw_ef512','hnsw_m32','ivf_sweep','fac_opq','fac_sq']:
    for r in L(n):
        if 'error' in r: print(n,'ERR',r['error'][:90]); continue
        print('%-12s %-26s B/ev %8.1f ratio %.5f rec %.3f p50 %9.3f p99 %9.3f qps1 %8.1f'%(n,r['name'],r['serialized_B_per_event'],r['serialized_over_predicted'],r['recall_at_k'],r['lat_ms_p50'],r['lat_ms_p99'],r['qps_1thread']))
