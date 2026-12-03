"""Synthetic integration test; numbers are not research results."""
from pathlib import Path
import tempfile, subprocess,sys,csv,json
with tempfile.TemporaryDirectory() as td:
    root=Path(td);train=root/'train';dev=root/'dev';train.mkdir();dev.mkdir()
    news=[['N1','sports','basketball','Team wins game','a','','',''],['N2','finance','stocks','Stocks rise sharply','b','','',''],['N3','sports','soccer','Soccer match tonight','c','','',''],['N4','finance','markets','Market report today','d','','','']]
    for d in (train,dev):
        with open(d/'news.tsv','w') as f:csv.writer(f,delimiter='\t').writerows(news)
    with open(train/'behaviors.tsv','w') as f:csv.writer(f,delimiter='\t').writerows([['1','U1','11/01/2019 09:00:00 AM','N1','N2-0 N1-1'],['2','U2','11/01/2019 10:00:00 AM','N2','N2-1 N3-0']])
    with open(dev/'behaviors.tsv','w') as f:csv.writer(f,delimiter='\t').writerows([['1','U1','11/02/2019 09:00:00 AM','N1','N3-1 N2-0'],['4','U2','11/03/2019 10:00:00 AM','N2','N4-1 N1-0']])
    with open(root/'extra.csv','w') as f:
        w=csv.writer(f);w.writerow(['impression_id','news_id','score','model']);w.writerows([['1','N3','.9','NAML'],['1','N2','.1','NAML'],['4','N4','.8','NAML'],['4','N1','.2','NAML']])
    cmd=[sys.executable,str(Path(__file__).with_name('evaluate_mind.py')),'--train-dir',str(train),'--dev-dir',str(dev),'--out-dir',str(root/'out'),'--score-csv',str(root/'extra.csv'),'--bootstrap','8']
    subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
    d=json.loads((root/'out'/'metrics.json').read_text())
    assert d['data']['test_impressions']==1
    assert d['data']['cross_split_impression_id_collisions']==1
    assert set(d['splits']['test']['metrics'])=={'MostPop','TitleTFIDF','NAML'}
    assert d['splits']['test']['metrics']['NAML']['AUC']==1.0
    assert (root/'out'/'test_cases.json').exists()
    print('Smoke test passed (synthetic only).')
