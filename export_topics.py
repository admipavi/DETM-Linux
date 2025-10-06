# guarda como scripts/export_topics.py y ejecútalo con `python scripts/export_topics.py`
import pickle, numpy as np, scipy.io as sio, os, csv
VOC="detm_data/min_df_10/vocab.pkl"
CKPT=os.environ.get("CKPT")  # exporta CKPT=$BEST antes de correr
beta = sio.loadmat(CKPT + "_beta.mat")["values"]   # (K,T,V)
vocab = pickle.load(open(VOC,"rb")); 
if isinstance(vocab, np.ndarray): vocab=vocab.tolist()
K,T,V = beta.shape
topn = 20
with open("experiments/topics_topwords.csv","w",newline="",encoding="utf-8") as f:
    w=csv.writer(f); w.writerow(["topic","time","rank","word"])
    for k in range(K):
        for t in range(T):
            top = beta[k,t].argsort()[-topn:][::-1]
            for r,i in enumerate(top,1):
                w.writerow([k,t,r,vocab[i]])
print("✓ exportado a experiments/topics_topwords.csv")
