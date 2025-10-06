# eval_detm_min.py
import argparse, json, numpy as np, pickle, torch
from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel

def top_words(beta, vocab, topn=10):
    tw = []
    for k in range(beta.shape[0]):
        idx = np.argsort(beta[k])[::-1][:topn]
        tw.append([vocab[i] for i in idx])
    return tw

def topic_diversity(tw):
    flat = [w for lst in tw for w in lst]
    return len(set(flat))/len(flat)

def doc_completion_ppl(model, bows_va, mask_ratio=0.5, splits=3):
    tot_ll, tot_wc = 0.0, 0
    V = bows_va.shape[1]
    for x in bows_va:
        wc = int(x.sum()); 
        if wc < 2: continue
        # expand indices
        words = np.repeat(np.arange(V), x.astype(int))
        for _ in range(splits):
            m = np.random.rand(words.size) < mask_ratio
            obs_idx, hid_idx = words[~m], words[m]
            if hid_idx.size==0 or obs_idx.size==0: continue
            obs = np.bincount(obs_idx, minlength=V)
            with torch.no_grad():
                theta = model.infer_theta(obs)              # implementado en tu detm.py
                logits = model.theta_to_word_logits(theta)  # p(w|z) ~ softmax
                pw = torch.softmax(logits, dim=-1).cpu().numpy().ravel()
            tot_ll += np.log(pw[hid_idx] + 1e-12).sum()
            tot_wc += hid_idx.size
    return float(np.exp(-tot_ll/max(tot_wc,1)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)                 # carpeta de un run
    ap.add_argument("--vocab_pkl", default="detm_data/min_df_10/vocab.pkl")
    ap.add_argument("--texts_npz", default="detm_data/min_df_10/texts_va.npz") # tokens válidos (lista de listas) si tienes
    ap.add_argument("--bows_va",   default="detm_data/min_df_10/bow_va.npz")   # matriz valida (docs x V)
    ap.add_argument("--topn", type=int, default=10)
    args = ap.parse_args()

    # Carga modelo (state_dict) y vocab
    import detm                                  # tu módulo
    state = torch.load(f"{args.run_dir}/model.pt", map_location="cpu", weights_only=True)
    model = detm.load_from_state(state)          # implementa un helper en detm.py si no existe
    vocab = pickle.load(open(args.vocab_pkl, "rb"))
    if isinstance(vocab, np.ndarray): vocab = vocab.tolist()

    # Beta(K,V)
    beta = model.get_beta().detach().cpu().numpy()
    tw = top_words(beta, vocab, topn=args.topn)

    # Diversidad
    div = topic_diversity(tw)

    # Coherencia (requiere textos tokenizados para NPMI/UMass con gensim)
    texts = np.load(args.texts_npz, allow_pickle=True)["texts"].tolist()
    dct = Dictionary(texts)
    cm_npmi = CoherenceModel(topics=tw, texts=texts, dictionary=dct, coherence="c_npmi")
    cm_umass= CoherenceModel(topics=tw, texts=texts, dictionary=dct, coherence="u_mass")
    npmi = float(cm_npmi.get_coherence())
    umass= float(cm_umass.get_coherence())

    # Perplejidad doc-completion sobre valid
    bows_va = np.load(args.bows_va)["bows"]       # (N_valid, V), ajusta a tu formato
    ppl = doc_completion_ppl(model, bows_va)

    print(json.dumps({
        "run": args.run_dir,
        "ppl_doc_completion": ppl,
        "coh_npmi": npmi,
        "coh_umass": umass,
        "topic_div_top10": div
    }, indent=2))

if __name__ == "__main__":
    main()
