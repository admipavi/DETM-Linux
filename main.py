#/usr/bin/python
from __future__ import print_function

import argparse
import torch
import pickle
import numpy as np
import os
import math
import random
import sys
import matplotlib.pyplot as plt
#import seaborn as sns
import scipy.io

import data

from sklearn.decomposition import PCA
from torch import nn, optim
from torch.nn import functional as F

from detm import DETM
from utils import nearest_neighbors, get_topic_coherence

parser = argparse.ArgumentParser(description='The Embedded Topic Model')

### data and file related arguments
parser.add_argument('--dataset', type=str, default='un', help='name of corpus')
parser.add_argument('--data_path', type=str, default='un/', help='directory containing data')
parser.add_argument('--emb_path', type=str, default='custom/_rho_300d.npy', help='directory containing embeddings')
parser.add_argument('--save_path', type=str, default='./results', help='path to save results')
parser.add_argument('--batch_size', type=int, default=1000, help='number of documents in a batch for training')
parser.add_argument('--min_df', type=int, default=100, help='to get the right data..minimum document frequency')

### model-related arguments
parser.add_argument('--num_topics', type=int, default=50, help='number of topics')
parser.add_argument('--rho_size', type=int, default=300, help='dimension of rho')
parser.add_argument('--emb_size', type=int, default=300, help='dimension of embeddings')
parser.add_argument('--t_hidden_size', type=int, default=800, help='dimension of hidden space of q(theta)')
parser.add_argument('--theta_act', type=str, default='relu', help='tanh, softplus, relu, rrelu, leakyrelu, elu, selu, glu)')
parser.add_argument('--train_embeddings', type=int, default=1, help='whether to fix rho or train it')
parser.add_argument('--eta_nlayers', type=int, default=3, help='number of layers for eta')
parser.add_argument('--eta_hidden_size', type=int, default=200, help='number of hidden units for rnn')
parser.add_argument('--delta', type=float, default=0.005, help='prior variance')

### optimization-related arguments
parser.add_argument('--lr', type=float, default=0.005, help='learning rate')
parser.add_argument('--lr_factor', type=float, default=4.0, help='divide learning rate by this')
parser.add_argument('--epochs', type=int, default=100, help='number of epochs to train')
parser.add_argument('--mode', type=str, default='train', help='train or eval model')
parser.add_argument('--optimizer', type=str, default='adam', help='choice of optimizer')
parser.add_argument('--seed', type=int, default=2019, help='random seed (default: 1)')
parser.add_argument('--enc_drop', type=float, default=0.0, help='dropout rate on encoder')
parser.add_argument('--eta_dropout', type=float, default=0.0, help='dropout rate on rnn for eta')
parser.add_argument('--clip', type=float, default=0.0, help='gradient clipping')
parser.add_argument('--nonmono', type=int, default=10, help='number of bad hits allowed')
parser.add_argument('--wdecay', type=float, default=1.2e-6, help='some l2 regularization')
parser.add_argument('--anneal_lr', type=int, default=0, help='whether to anneal the learning rate or not')
parser.add_argument('--bow_norm', type=int, default=1, help='normalize the bows or not')

### evaluation, visualization, and logging-related arguments
parser.add_argument('--num_words', type=int, default=20, help='number of words for topic viz')
parser.add_argument('--log_interval', type=int, default=10, help='when to log training')
parser.add_argument('--visualize_every', type=int, default=1, help='when to visualize results')
parser.add_argument('--eval_batch_size', type=int, default=1000, help='input batch size for evaluation')
parser.add_argument('--load_from', type=str, default='', help='the name of the ckpt to eval from')
parser.add_argument('--tc', type=int, default=0, help='whether to compute tc or not')

### evaluation, visualization, and logging-related arguments
parser.add_argument('--patience', type=int, default=10,
                    help='épocas sin mejora para parar (early stopping)')
parser.add_argument('--min_improve', type=float, default=1e-4,
                    help='mejora relativa mínima de val_ppl para resetear paciencia')
parser.add_argument('--kl_warmup', type=int, default=30,
                    help='épocas para subir el peso del KL de 0→1')

parser.add_argument("--stopwords_file", type=str, default="preprocess/stop_all.txt")
parser.add_argument("--no_stop", action="store_true", help="Desactiva stopwords (debug)")

# 1.0 = sin efecto (backward compatible)
parser.add_argument("--softmax_tau",type=float,default=1.0,help="Temperatura para la softmax de beta (τ<1 afila, τ>1 suaviza).")

args = parser.parse_args()

pca = PCA(n_components=2)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

## set seed  ### PATCH reproducibilidad
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.backends.cudnn.deterministic = True
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

## get data
# 1. vocabulary
print('Getting vocabulary ...')
# Resolver directorio de datos (acepta base o ya min_df_XX)
expected = f"min_df_{args.min_df}"
data_dir = args.data_path
if os.path.basename(os.path.normpath(data_dir)) != expected:
    data_dir = os.path.join(data_dir, expected)

print(f"[info] usando data_dir = {data_dir}")

# (opcional pero útil): verificación rápida
vocab_pkl = os.path.join(data_dir, 'vocab.pkl')
if not os.path.exists(vocab_pkl):
    raise FileNotFoundError(f"No se encontró {vocab_pkl}. Revisa --data_path y --min_df.")

# Cargar splits
vocab, train, valid, test = data.get_data(data_dir, temporal=True)
vocab_size = len(vocab)
args.vocab_size = vocab_size

# 2. cargar splits primero (tokens/counts/times)  ### PATCH: reordenado
print('Getting training data ...')
train_tokens = train['tokens']
train_counts = train['counts']
train_times  = train['times']

print('Getting validation data ...')
valid_tokens = valid['tokens']
valid_counts = valid['counts']
valid_times  = valid['times']

print('Getting testing data ...')
test_tokens  = test['tokens']
test_counts  = test['counts']
test_times   = test['times']
test_1_tokens = test['tokens_1']
test_1_counts = test['counts_1']
test_2_tokens = test['tokens_2']
test_2_counts = test['counts_2']

# 3. num_docs por split
args.num_docs_train = len(train_tokens)
args.num_docs_valid = len(valid_tokens)
args.num_docs_test  = len(test_tokens)
args.num_docs_test_1 = len(test_1_tokens)
args.num_docs_test_2 = len(test_2_tokens)

# 4. num_times robusto = max global + 1  ### PATCH: cálculo correcto de timestamps
_all_times = np.concatenate([train_times, valid_times, test_times])
args.num_times = int(np.max(_all_times)) + 1
print(f"[info] num_times fijado a {args.num_times} (max time global + 1)")

# 5. rnn inputs (ya con num_times correcto)
train_rnn_inp = data.get_rnn_input(
    train_tokens, train_counts, train_times, args.num_times, args.vocab_size, args.num_docs_train)

valid_rnn_inp = data.get_rnn_input(
    valid_tokens, valid_counts, valid_times, args.num_times, args.vocab_size, args.num_docs_valid)

test_rnn_inp = data.get_rnn_input(
    test_tokens, test_counts, test_times, args.num_times, args.vocab_size, args.num_docs_test)

test_1_rnn_inp = data.get_rnn_input(
    test_1_tokens, test_1_counts, test_times, args.num_times, args.vocab_size, args.num_docs_test_1)  # PATCH: usa _1

test_2_rnn_inp = data.get_rnn_input(
    test_2_tokens, test_2_counts, test_times, args.num_times, args.vocab_size, args.num_docs_test_2)  # PATCH: usa _2

## get embeddings
print('Getting embeddings ...')
emb_path = args.emb_path

if not os.path.exists(emb_path):
    raise FileNotFoundError(f"No existe --emb_path: {emb_path}")

if emb_path.endswith(".npy"):
    # ====== Carga matriz ρ ALINEADA (V×E) ======
    R = np.load(emb_path)
    if R.ndim != 2:
        raise ValueError(f"El .npy debe ser 2D (V×E); obtuve shape={R.shape}")
    V, E = R.shape
    if V != len(vocab):
        raise ValueError(f"V en .npy ({V}) ≠ len(vocab) ({len(vocab)}). "
                         "Genera el .npy con el mismo vocab.pkl.")
    if E != args.emb_size:
        raise ValueError(f"E en .npy ({E}) ≠ --emb_size ({args.emb_size}). "
                         "Ajusta --emb_size/--rho_size o re-genera el .npy.")
    embeddings = torch.from_numpy(R.astype(np.float32)).to(device)
    words_found = V
    print(f"[emb] Cargado ρ alineado .npy: shape={R.shape} (cobertura 100%)")

else:
    # ====== Carga .txt estilo word2vec ======
    vectors = {}
    with open(emb_path, 'rb') as f:
        for l in f:
            line = l.decode('utf-8', errors='ignore').strip().split()
            if not line:
                continue
            # salta cabecera "N D"
            if len(line) == 2 and line[0].isdigit() and line[1].isdigit():
                continue
            word = line[0]
            if word in vocab:
                arr = np.asarray(line[1:], dtype=np.float32)
                if arr.shape[0] == args.emb_size:
                    vectors[word] = arr

    embeddings_np = np.random.normal(
        scale=0.6, size=(len(vocab), args.emb_size)
    ).astype(np.float32)

    words_found = 0
    for i, w in enumerate(vocab):
        if w in vectors:
            embeddings_np[i] = vectors[w]
            words_found += 1

    embeddings = torch.from_numpy(embeddings_np).to(device)
    print(f"[emb] TXT cargado: cobertura {words_found}/{len(vocab)} "
          f"({words_found/len(vocab)*100:.2f}%).")

# ===== sanity: asegurar rho_size consistente con E real =====
if getattr(args, "rho_size", args.emb_size) != embeddings.shape[1]:
    print(f"[warn] rho_size ({args.rho_size}) ≠ emb_size real ({embeddings.shape[1]}). Ajustando rho_size.")
    args.rho_size = int(embeddings.shape[1])

args.embeddings_dim = tuple(embeddings.size())

print('\n')
print('=*'*100)
print('Training a Dynamic Embedded Topic Model on {} with the following settings: {}'.format(args.dataset.upper(), args))
print('=*'*100)

## define checkpoint
# --- justo arriba asegúrate de tener:
# import os, math

def _ckpt_base():
    # nombre base del checkpoint (sin sufijos .mat ni _last)
    return os.path.join(
        args.save_path,
        f"detm_{args.dataset}"
        f"_K_{args.num_topics}"
        f"_Htheta_{args.t_hidden_size}"
        f"_Optim_{args.optimizer}"
        f"_Clip_{args.clip}"
        f"_ThetaAct_{args.theta_act}"
        f"_Lr_{args.lr}"
        f"_Bsz_{args.batch_size}"
        f"_RhoSize_{args.rho_size}"
        f"_L_{args.eta_nlayers}"
        f"_minDF_{args.min_df}"
        f"_trainEmbeddings_{args.train_embeddings}"
    )

# Crea el directorio base de salida siempre
os.makedirs(args.save_path, exist_ok=True)

# ===== Resolver ckpt de forma robusta =====
if args.mode == 'eval':
    # 1) partir de --load_from si viene; si es un .mat, quitar sufijo
    ckpt = (args.load_from or "").strip()
    for suf in ("_beta.mat", "_rho.mat", "_alpha.mat"):
        if ckpt.endswith(suf):
            ckpt = ckpt[: -len(suf)]
            break

    # 2) si no viene o no existe, intenta el más reciente en save_path
    if not ckpt or not os.path.exists(ckpt):
        candidates = [
            os.path.join(args.save_path, f)
            for f in os.listdir(args.save_path)
            if f.startswith(f"detm_{args.dataset}_K_{args.num_topics}_")
            and not f.endswith(".mat")
        ]
        if candidates:
            ckpt = sorted(candidates, key=os.path.getmtime, reverse=True)[0]
        else:
            # último recurso: patrón base (fallará al cargar si no existe)
            ckpt = _ckpt_base()
else:
    # en train partimos de un nombre nuevo (no cargamos aquí)
    ckpt = _ckpt_base()

# ruta al "último" de cada época
ckpt_last = ckpt + "_last"

# Asegura la carpeta donde van los ckpts (por si save_path incluye subcarpetas)
ckpt_dir = os.path.dirname(ckpt) or "."
os.makedirs(ckpt_dir, exist_ok=True)

# ===== define model and optimizer =====
if args.mode == 'eval':
    # Cargar SIEMPRE desde ckpt resuelto arriba
    print('Loading checkpoint from {}'.format(ckpt))
    with open(ckpt, 'rb') as f:
        model = torch.load(f)
else:
    # Entrenamiento fresco (si quisieras soportar "resume", se puede añadir una flag aparte)
    model = DETM(args, embeddings)
    model.tau = getattr(model, "tau", 1.0)
    model.tau = args.softmax_tau

print('\nDETM architecture: {}'.format(model))
model.to(device)

if args.optimizer == 'adam':
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wdecay)
elif args.optimizer == 'adagrad':
    optimizer = optim.Adagrad(model.parameters(), lr=args.lr, weight_decay=args.wdecay)
elif args.optimizer == 'adadelta':
    optimizer = optim.Adadelta(model.parameters(), lr=args.lr, weight_decay=args.wdecay)
elif args.optimizer == 'rmsprop':
    optimizer = optim.RMSprop(model.parameters(), lr=args.lr, weight_decay=args.wdecay)
elif args.optimizer == 'asgd':
    optimizer = optim.ASGD(model.parameters(), lr=args.lr, t0=0, lambd=0., weight_decay=args.wdecay)
    
else:
    print('Defaulting to vanilla SGD')
    optimizer = optim.SGD(model.parameters(), lr=args.lr)

def _has_bad(x):
    if x is None:
        return False
    v = float(x.detach().mean().abs().item()) if torch.is_tensor(x) else float(x)
    return torch.isnan(x).any().item() if torch.is_tensor(x) else False or math.isinf(v)

def train(epoch):
    """Entrena una época completa; si detecta NaN/Inf en un batch, lo salta
    y reduce el LR, pero NO sale de la época.
    """
    kl_warmup_epochs = args.kl_warmup 
    kl_weight = min(1.0, epoch / max(1, kl_warmup_epochs))
    model.train()   

    acc_loss = acc_nll = acc_kl_theta = acc_kl_eta = acc_kl_alpha = 0.0
    cnt = 0

    # baraja y trocea índices
    indices = torch.randperm(args.num_docs_train)
    indices = torch.split(indices, args.batch_size)

    for idx, ind in enumerate(indices):
        optimizer.zero_grad()
        model.zero_grad()

        data_batch, times_batch = data.get_batch(
            train_tokens, train_counts, ind,
            args.vocab_size, args.emb_size, temporal=True, times=train_times
        )

        # evita divisiones por 0
        sums = data_batch.sum(1, keepdim=True) + 1e-12
        normalized = data_batch / sums if args.bow_norm else data_batch

        # -------- forward
        loss, nll, kl_alpha, kl_eta, kl_theta = model(
        bows_BV=data_batch,
        normalized_bows_BV=normalized,
        times_B=times_batch,
        rnn_inp_TV=train_rnn_inp,
        num_docs_total=args.num_docs_train,
        kl_weight=kl_weight
    )   

        # si algo vino mal, baja LR y SALTA SOLO ESTE BATCH
        bad = any([
            torch.isnan(loss).any(),
            torch.isinf(loss).any(),
            torch.isnan(nll).any(),
            torch.isnan(kl_alpha).any(),
            torch.isnan(kl_eta).any(),
            torch.isnan(kl_theta).any(),
        ])
        if bad:
            print(f"[WARN] NaN/Inf detectado en batch {idx}/{len(indices)-1}. "
                  f"Reduciendo LR y saltando este batch.")
            for pg in optimizer.param_groups:
                pg['lr'] = max(pg['lr'] * 0.5, 1e-6)
            continue  # <--- clave: NO 'return'

        # -------- backward
        loss.backward()
        if args.clip and args.clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        optimizer.step()

        # métricas
        acc_loss += float(loss.detach().item())
        acc_nll += float(nll.detach().item())
        acc_kl_alpha += float(kl_alpha.detach().item())
        acc_kl_eta += float(kl_eta.detach().item())
        acc_kl_theta += float(kl_theta.detach().item())
        cnt += 1

        if idx % args.log_interval == 0 and idx > 0:
            lr = optimizer.param_groups[0]['lr']
            print(f"Epoch: {epoch} .. batch: {idx}/{len(indices)} .. LR: {lr} "
                  f".. KL_theta: {acc_kl_theta/cnt:.2f} .. KL_eta: {acc_kl_eta/cnt:.2f} "
                  f".. KL_alpha: {acc_kl_alpha/cnt:.2f} .. Rec_loss: {acc_nll/cnt:.2f} "
                  f".. NELBO: {acc_loss/cnt:.2f}")

    # resumen de época (puede ser 0 si TODOS los batches se saltaron)
    lr = optimizer.param_groups[0]['lr']
    print('*' * 100)
    print(f"Epoch----->{epoch} .. LR: {lr} .. KL_theta: {acc_kl_theta/max(cnt,1):.2f} "
          f".. KL_eta: {acc_kl_eta/max(cnt,1):.2f} .. KL_alpha: {acc_kl_alpha/max(cnt,1):.2f} "
          f".. Rec_loss: {acc_nll/max(cnt,1):.2f} .. NELBO: {acc_loss/max(cnt,1):.2f}")
    print('*' * 100)


def visualize():
    """Visualizes topics and embeddings and word usage evolution."""
    model.eval()
    with torch.no_grad():
        alpha = model.mu_q_alpha                  # (K, T, L)
        beta = model.get_beta(alpha)              # (K, T, V)
        print('beta: ', beta.size())
        print('\n' + '#'*100)
        print('Visualize topics...')

        # Elegir 3 tiempos representativos
        tt = [0, max(0, args.num_times // 2), args.num_times - 1]
        times = sorted({t for t in tt if 0 <= t < args.num_times})

        # === OBTENER MATRIZ ρ (V, E) DE FORMA ROBUSTA ===
        if hasattr(model, 'rho'):                         # caso entrenable
            embeddings_ = model.rho.weight               # (V, E)
        elif hasattr(model, 'rho_static'):               # caso fija
            embeddings_ = model.rho_static               # (V, E)
        else:
            raise AttributeError("No encuentro ni 'rho' ni 'rho_static' en el modelo DETM.")
        embeddings_ = embeddings_.detach().cpu()         # para nearest_neighbors

        for k in range(args.num_topics):
            for t in times:
                gamma = beta[k, t, :]
                # selecciono top-N del tópico k en el tiempo t
                top_idx = gamma.cpu().numpy().argsort()[-min(10, args.num_words):]
                queries = [vocab[i] for i in top_idx]

                print(f"Topic {k} .. Time: {t} ===> {[vocab[i] for i in top_idx]}")
                print('Visualize word embeddings ...')
                for word in queries:
                    nn = nearest_neighbors(word, embeddings_, vocab, args.num_words)
                    print(f"word: {word} .. neighbors: {nn}")

                      
def _eta_helper(rnn_inp):
    inp = model.q_eta_map(rnn_inp).unsqueeze(1)
    hidden = model.init_hidden()
    output, _ = model.q_eta(inp, hidden)
    output = output.squeeze()
    etas = torch.zeros(model.num_times, model.num_topics).to(device)
    inp_0 = torch.cat([output[0], torch.zeros(model.num_topics,).to(device)], dim=0)
    etas[0] = model.mu_q_eta(inp_0)
    for t in range(1, model.num_times):
        inp_t = torch.cat([output[t], etas[t-1]], dim=0)
        etas[t] = model.mu_q_eta(inp_t)
    return etas

def get_eta(source):
    model.eval()
    with torch.no_grad():
        if source == 'val':
            rnn_inp = valid_rnn_inp
            return _eta_helper(rnn_inp)
        else:
            rnn_1_inp = test_1_rnn_inp
            return _eta_helper(rnn_1_inp)

def get_theta(eta, bows):
    model.eval()
    with torch.no_grad():
        inp = torch.cat([bows, eta], dim=1)
        q_theta = model.q_theta(inp)
        mu_theta = model.mu_q_theta(q_theta)
        theta = F.softmax(mu_theta, dim=-1)
        return theta

def get_completion_ppl(source):
    """Returns document (or doc-completion) perplexity."""
    model.eval()
    with torch.no_grad():
        alpha = model.mu_q_alpha

        if source == 'val':
            indices = torch.split(torch.arange(args.num_docs_valid), args.eval_batch_size)
            tokens, counts, times = valid_tokens, valid_counts, valid_times
            eta = get_eta('val')  # (T, K)

            total_nll = 0.0
            total_words = 0.0
            for ind in indices:
                data_batch, times_batch = data.get_batch(
                    tokens, counts, ind, args.vocab_size, args.emb_size, temporal=True, times=times
                )
                # palabras en el batch (evita 0 para división)
                words = data_batch.sum(1)                      # (B,)
                mask  = words > 0
                if mask.sum() == 0:
                    continue
                data_batch = data_batch[mask]
                times_batch = times_batch[mask]
                words = words[mask]

                # normalización para la q(theta)
                sums = data_batch.sum(1, keepdim=True) + 1e-12
                normalized_data_batch = data_batch / sums if args.bow_norm else data_batch

                # theta, beta y NLL
                eta_td  = eta[times_batch.long()]              # (B, K)
                theta   = get_theta(eta_td, normalized_data_batch)  # (B, K)
                alpha_td= alpha[:, times_batch.long(), :]      # (K, B, L)
                beta    = model.get_beta(alpha_td).permute(1,0,2)   # (B, K, V)

                p_w = torch.bmm(theta.unsqueeze(1), beta).squeeze(1) # (B, V)
                p_w = p_w.clamp_min(1e-30)
                loglik = torch.log(p_w)
                nll = -(loglik * data_batch).sum(-1)                 # (B,)

                total_nll   += nll.sum().item()
                total_words += words.sum().item()

            ppl = float('inf')
            if total_words > 0:
                avg_nll = total_nll / total_words
                ppl = math.exp(avg_nll)
            print('*'*100); print(f'{source.upper()} PPL: {ppl:.3f}'); print('*'*100)
            return round(ppl, 3)

        else:
            # Doc completion: mitad 1 para theta, mitad 2 para NLL
            indices = torch.split(torch.arange(args.num_docs_test), args.eval_batch_size)
            tokens_1, counts_1 = test_1_tokens, test_1_counts
            tokens_2, counts_2 = test_2_tokens, test_2_counts
            eta_1 = get_eta('test')

            total_nll = 0.0
            total_words = 0.0
            for ind in indices:
                # mitad 1 -> theta
                data_batch_1, times_batch_1 = data.get_batch(
                    tokens_1, counts_1, ind, args.vocab_size, args.emb_size, temporal=True, times=test_times
                )
                words_1 = data_batch_1.sum(1)
                mask1 = words_1 > 0
                if mask1.sum() == 0:
                    continue
                data_batch_1 = data_batch_1[mask1]
                times_batch_1 = times_batch_1[mask1]

                sums_1 = data_batch_1.sum(1, keepdim=True) + 1e-12
                normalized_data_batch_1 = data_batch_1 / sums_1 if args.bow_norm else data_batch_1
                eta_td_1 = eta_1[times_batch_1.long()]
                theta = get_theta(eta_td_1, normalized_data_batch_1)   # (B, K)

                # mitad 2 -> NLL
                data_batch_2, times_batch_2 = data.get_batch(
                    tokens_2, counts_2, ind, args.vocab_size, args.emb_size, temporal=True, times=test_times
                )
                words_2 = data_batch_2.sum(1)
                mask2 = words_2 > 0
                if mask2.sum() == 0:
                    continue
                data_batch_2 = data_batch_2[mask2]
                times_batch_2 = times_batch_2[mask2]
                words_2 = words_2[mask2]

                alpha_td = alpha[:, times_batch_2.long(), :]           # (K, B, L)
                beta = model.get_beta(alpha_td).permute(1,0,2)         # (B, K, V)

                p_w = torch.bmm(theta[:beta.size(0)].unsqueeze(1), beta).squeeze(1)  # alinea B
                p_w = p_w.clamp_min(1e-30)
                loglik = torch.log(p_w)
                nll = -(loglik * data_batch_2).sum(-1)                 # (B,)

                total_nll   += nll.sum().item()
                total_words += words_2.sum().item()

            ppl = float('inf')
            if total_words > 0:
                avg_nll = total_nll / total_words
                ppl = math.exp(avg_nll)
            print('*'*100); print(f'{source.upper()} Doc Completion PPL: {ppl:.3f}'); print('*'*100)
            return round(ppl, 3)


def _diversity_helper(beta, num_tops):
    list_w = np.zeros((args.num_topics, num_tops))
    for k in range(args.num_topics):
        gamma = beta[k, :]
        top_words = gamma.cpu().numpy().argsort()[-num_tops:][::-1]
        list_w[k, :] = top_words
    list_w = np.reshape(list_w, (-1))
    list_w = list(list_w)
    n_unique = len(np.unique(list_w))
    diversity = n_unique / (args.num_topics * num_tops)
    return diversity

def get_topic_quality():
    """Returns topic coherence and topic diversity.
    """
    model.eval()
    with torch.no_grad():
        alpha = model.mu_q_alpha
        beta = model.get_beta(alpha)
        print('beta: ', beta.size())

        print('\n')
        print('#'*100)
        print('Get topic diversity...')
        num_tops = 25
        TD_all = np.zeros((args.num_times,))
        for tt in range(args.num_times):
            TD_all[tt] = _diversity_helper(beta[:, tt, :], num_tops)
        TD = float(np.mean(TD_all))
        print('Topic Diversity is: {}'.format(TD))

        print('\n')
        print('Get topic coherence...')
        TC_all = []
        cnt_all = []
        for tt in range(args.num_times):
            tc, cnt = get_topic_coherence(beta[:, tt, :].cpu().numpy(), train_tokens, vocab)
            TC_all.append(tc)
            cnt_all.append(cnt)
        TC = float(np.mean(TC_all))
        print('TC_all: ', TC_all)

        print('\n')
        print('Get topic quality...')
        quality = TC * TD     # PATCH: antes usaba variables no definidas
        print('Topic Quality is: {}'.format(quality))
        print('#'*100)

if args.mode == 'train':
    # ===== Entrenamiento =====
    best_epoch = 0
    best_val_ppl = float('inf')
    epochs_no_improve = 0
    all_val_ppls = []

    # guarda SIEMPRE el "last", y si mejora, además el "best"
    ckpt_last = ckpt + "_last"
    os.makedirs(os.path.dirname(ckpt) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(ckpt_last) or ".", exist_ok=True)
    with open(ckpt_last, 'wb') as f:
        torch.save(model, f)


    for epoch in range(1, args.epochs + 1):
        train(epoch)
        if epoch % args.visualize_every == 0:
            visualize()

        # --- Validación
        val_ppl = get_completion_ppl('val')
        print('val_ppl:', val_ppl)

        # 1) Guarda SIEMPRE el último estado (aunque val_ppl sea NaN)
        with open(ckpt_last, 'wb') as f:
            torch.save(model, f)

      # Regla de mejora robusta
        def _rel_improve(old, new):
            # mejora relativa segura (si old es inf, cualquier finito mejora)
            if not math.isfinite(old):
                return math.isfinite(new)
            return (old - new) / max(old, 1e-9) >= args.min_improve
        improved = math.isfinite(val_ppl) and _rel_improve(best_val_ppl, val_ppl)
        if improved:
            with open(ckpt, 'wb') as f:
                torch.save(model, f)
            best_epoch = epoch
            best_val_ppl = val_ppl
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        all_val_ppls.append(val_ppl)

        # 3) Anneal opcional (solo si hay señal finita)
        if args.anneal_lr and len(all_val_ppls) > args.nonmono:
            prev_finite = [x for x in all_val_ppls[:-args.nonmono] if math.isfinite(x)]
            if prev_finite and math.isfinite(val_ppl):
                lr = optimizer.param_groups[0]['lr']
                if val_ppl > min(prev_finite) and lr > 1e-6:
                    optimizer.param_groups[0]['lr'] = lr / args.lr_factor
                    print(f"[anneal] lr -> {optimizer.param_groups[0]['lr']:.5g}")

        # 4) Early stopping por paciencia
        if epochs_no_improve >= args.patience:
            print(f"[early stop] sin mejora {epochs_no_improve} épocas; mejor @ {best_epoch} con PPL={best_val_ppl:.3f}")
            break

    # --- Al terminar: carga el mejor si existe; si no, el último
    to_load = ckpt if os.path.exists(ckpt) else ckpt_last
    with open(to_load, 'rb') as f:
        model = torch.load(f)  # (opcional: migra a state_dict más adelante)    
    setattr(model, "tau", getattr(model, "tau", 1.0))
    model.tau = args.softmax_tau
    model = model.to(device).eval()

    # --- Guardar matrices y métricas
    with torch.no_grad():
        print('saving topic matrix beta...')
        alpha = model.mu_q_alpha
        beta = model.get_beta(alpha).cpu().numpy()
        scipy.io.savemat(ckpt + '_beta.mat', {'values': beta}, do_compression=True)

        if args.train_embeddings:
            print('saving word embedding matrix rho...')
            rho = model.rho.weight.cpu().numpy()
            scipy.io.savemat(ckpt + '_rho.mat', {'values': rho}, do_compression=True)

        print('computing validation perplexity...')
        val_ppl = get_completion_ppl('val')
        print('computing test perplexity...')
        test_ppl = get_completion_ppl('test')

else:
    # ===== Evaluación =====
    # Si el ckpt "best" no existe, usa el "last" para no fallar
    to_load = ckpt if os.path.exists(ckpt) else (ckpt + "_last")
    with open(to_load, 'rb') as f:
        model = torch.load(f)
    model = model.to(device)

    print('saving alpha...')
    with torch.no_grad():
        alpha = model.mu_q_alpha.cpu().numpy()
        scipy.io.savemat(ckpt + '_alpha.mat', {'values': alpha}, do_compression=True)

    print('computing validation perplexity...')
    val_ppl = get_completion_ppl('val')
    print('computing test perplexity...')
    test_ppl = get_completion_ppl('test')
    print('computing topic coherence and topic diversity...')
    get_topic_quality()
    print('visualizing topics and embeddings...')
    visualize()

