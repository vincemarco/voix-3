# enr.py <liste.json> <part> <parts> <sortie> : [[cle, texte dit], ...] -> <sortie>/<2>/<cle>.mp3
import sys,json,os,subprocess,glob,time
import numpy as np
f,p,n,O=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
l=os.path.basename(f)[:2];W=json.load(open(f))[p::n];DEB=sys.argv[5] if len(sys.argv)>5 else '24k'
if l=='no':
    from piper import PiperVoice
    v=PiperVoice.load(glob.glob('m/*no_NO*/*.onnx')[0]);SR=v.config.sample_rate
    say=lambda x:(np.concatenate([c.audio_float_array for c in v.synthesize(x)]).astype('float32'),SR)
else:
    import sherpa_onnx as s
    D=glob.glob('m/*supertonic*/')[0]
    m=s.OfflineTtsSupertonicModelConfig(**{k:D+k+'.int8.onnx' for k in('duration_predictor','text_encoder','vector_estimator','vocoder')},tts_json=D+'tts.json',unicode_indexer=D+'unicode_indexer.bin',voice_style=D+'voice.bin')
    t=s.OfflineTts(s.OfflineTtsConfig(model=s.OfflineTtsModelConfig(supertonic=m,num_threads=1,provider='cpu')))
    def say(x):
        g=s.GenerationConfig();g.sid=0;g.num_steps=12;g.speed=1.0;g.extra={'lang':l};a=t.generate(x,g);return np.array(a.samples,dtype='float32'),a.sample_rate
z=time.time();ko=0
for i,(c,x) in enumerate(W):
    q=f'{O}/{c[:2]}/{c}.mp3'
    if os.path.exists(q): continue
    if x[-1] not in '.!?;:': x+='.'
    try:
        a,sr=say(x);w=np.where(abs(a)>.008)[0];a=a[max(0,w[0]-int(.03*sr)):w[-1]+int(.08*sr)];a=np.concatenate([a/abs(a).max()*.85,np.zeros(int(.2*sr),'float32')])
    except Exception as e: ko+=1;print('KO',c,x,e,flush=True);continue
    os.makedirs(os.path.dirname(q),exist_ok=True)
    subprocess.run(['ffmpeg','-y','-loglevel','error','-f','f32le','-ar',str(sr),'-ac','1','-i','-','-ar','24000','-b:a',DEB,'-map_metadata','-1','-id3v2_version','0','-write_xing','0',q],input=a.astype('float32').tobytes(),check=True)
    if i%200==0: print(i,len(W),round(time.time()-z),flush=True)
print('fini',p,len(W),'KO',ko,round(time.time()-z),'s')
