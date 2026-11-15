import json
V='vldb/v2_'
def L(n):
    try: return json.load(open(V+n+'.json'))
    except Exception as e: return []
b=L('dk_build')
if b:
    f=b['files']; N=b['N']; tot=sum(f.values())
    print('DISKANN build %.0fs rss %.0fGB  disk.index %.1f B/ev  pq_compressed %.1f B/ev  total %.1f B/ev'%(b['build_s'],b['peak_rss_MB']/1024,f.get('ann_disk.index',0)/N,f.get('ann_pq_compressed.bin',0)/N,tot/N))
    print('  files',{k:round(v/1e9,3) for k,v in f.items()})
for r in L('dk_search'): print('DISKANN %-22s rec %.3f p50 %8.3f p95 %8.3f p99 %8.3f searchRSS %.0fMB'%(r['name'],r['recall_at_k'],r['lat_ms_p50'],r['lat_ms_p95'],r['lat_ms_p99'],r['search_peak_rss_MB']))
for n in ('disk_nvme',):
    for r in L(n):
        if 'error' in r: print(n,'ERR',r['error'][:100]); continue
        print('DISKPQ-NVME %-18s res %.1f B/ev scan %8d rec %.3f p50 %8.2f p95 %8.2f p99 %8.2f'%(r['name'],r['predicted_B_per_event'],r['bytes_scanned_per_query'],r['recall_at_k'],r['lat_ms_p50'],r['lat_ms_p95'],r['lat_ms_p99']))
for n in ('ondisk_nvme','ondisk_ivf'):
    for r in L(n): print('%-11s %-30s res %.2f disk %.1f B/ev scan %9.0f rec %.3f p50 %8.3f p99 %8.3f'%(n,r['name'],r['resident_B_per_event'],r['disk_B_per_event'],r['bytes_scanned_per_query'],r['recall_at_k'],r['lat_ms_p50'],r['lat_ms_p99']))
for n in ('upd_a','upd_hnsw','upd_hnswlib'):
    for r in L(n):
        i=r['insert']; d=r['delete']
        print('UPD %-8s build %6.0fs ins1 %9.0f/s (p99 %.3fms) ins100 %9.0f/s ins10k %9.0f/s  del %s'%(r['kind'],r['build_s'],i['1']['events_per_s'],i['1']['ms_per_batch_p99'],i['100']['events_per_s'],i['10000']['events_per_s'],('%.0f/s %s'%(d['events_per_s'],d['semantics'])) if 'events_per_s' in d else 'unsupported'))
for k in (1,2,4,8,16,32):
    for r in L('tenfix_k%d'%k):
        if 'error' in r: print('ERR',k,r); continue
        t=r['per_tenant']
        print('TENFIX k=%2d %-28s qps %9.1f p50 %7.3f p99 %7.3f  tenant-p99 %.3f..%.3f  B/ev %.1f'%(k,r['name'],r['agg_qps'],r['p50'],r['p99'],min(x['p99'] for x in t),max(x['p99'] for x in t),r['resident_B_per_event']))
