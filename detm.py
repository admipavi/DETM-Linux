# detm.py
# -----------------------------------------
# Dynamic Embedded Topic Model (DETM) estable
# -----------------------------------------
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np 
from typing import Optional, Union

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
'''
class DETM(nn.Module):
    def __init__(self, args, embeddings: torch.Tensor | None = None):
        super().__init__()

        # ----- hiperparámetros -----
        self.num_topics       = int(args.num_topics)
        self.num_times        = int(args.num_times)
        self.vocab_size       = int(args.vocab_size)
        self.t_hidden_size    = int(args.t_hidden_size)
        self.eta_hidden_size  = int(args.eta_hidden_size)
        self.rho_size         = int(args.rho_size)
        self.emb_size         = int(args.emb_size)
        self.enc_drop         = float(args.enc_drop)
        self.eta_nlayers      = int(args.eta_nlayers)
        self.eta_dropout      = float(args.eta_dropout)
        self.delta            = float(args.delta)
        self.train_embeddings = bool(args.train_embeddings)

        self.theta_act = self._get_activation(args.theta_act)
        self.t_drop    = nn.Dropout(self.enc_drop)

        # ----- matriz de embeddings ρ -----
        # Si entrenamos embeddings: Linear(L->V) con pesos (V,L).
        # Si NO: registramos matriz fija (V,E) como buffer rho_static (con E == rho_size).
        if self.train_embeddings:
            self.rho = nn.Linear(self.rho_size, self.vocab_size, bias=False)
            if isinstance(embeddings, torch.Tensor):
                if embeddings.shape != (self.vocab_size, self.rho_size):
                    raise ValueError(
                        f"Se esperaba embeddings con shape (V,L)=({self.vocab_size},{self.rho_size}), "
                        f"recibido {tuple(embeddings.shape)}"
                    )
                with torch.no_grad():
                    self.rho.weight.copy_(embeddings.to(self.rho.weight.dtype))
        else:
            if embeddings is None:
                raise ValueError("Con train_embeddings=0 debes pasar 'embeddings' (V,E).")
            if embeddings.shape[1] != self.rho_size:
                raise ValueError(
                    f"rho_size ({self.rho_size}) debe coincidir con emb_size de embeddings ({embeddings.shape[1]})"
                )
            self.register_buffer("rho_static", embeddings.detach().clone().float())

        # ----- parámetros variacionales de α (K, T, L) -----
        # Inicialización estable: μ=0, logσ²=0 (σ=1)
        self.mu_q_alpha       = nn.Parameter(torch.zeros(self.num_topics, self.num_times, self.rho_size))
        self.logsigma_q_alpha = nn.Parameter(torch.zeros(self.num_topics, self.num_times, self.rho_size))

        # ----- encoder q(θ|bow, η_t) -----
        self.q_theta = nn.Sequential(
            nn.Linear(self.vocab_size + self.num_topics, self.t_hidden_size),
            self.theta_act,
            nn.Linear(self.t_hidden_size, self.t_hidden_size),
            self.theta_act,
        )
        self.mu_q_theta       = nn.Linear(self.t_hidden_size, self.num_topics, bias=True)
        self.logsigma_q_theta = nn.Linear(self.t_hidden_size, self.num_topics, bias=True)

        # ----- encoder q(η) (LSTM sobre input temporal) -----
        self.q_eta_map = nn.Linear(self.vocab_size, self.eta_hidden_size)
        lstm_drop = self.eta_dropout if self.eta_nlayers > 1 else 0.0
        self.q_eta    = nn.LSTM(self.eta_hidden_size, self.eta_hidden_size,
                                num_layers=self.eta_nlayers, dropout=lstm_drop)
        self.mu_q_eta       = nn.Linear(self.eta_hidden_size + self.num_topics, self.num_topics, bias=True)
        self.logsigma_q_eta = nn.Linear(self.eta_hidden_size + self.num_topics, self.num_topics, bias=True)

'''
class DETM(nn.Module):
    def __init__(self, args, embeddings: torch.Tensor | np.ndarray | None = None):
        super().__init__()

        # ----- hiperparámetros -----
        self.num_topics       = int(args.num_topics)
        self.num_times        = int(args.num_times)
        self.vocab_size       = int(args.vocab_size)
        self.t_hidden_size    = int(args.t_hidden_size)
        self.eta_hidden_size  = int(args.eta_hidden_size)
        self.rho_size         = int(args.rho_size)   # ← dimensión L de ρ/alpha
        self.emb_size         = int(args.emb_size)   # ← dimensión E de embeddings de entrada
        self.enc_drop         = float(args.enc_drop)
        self.eta_nlayers      = int(args.eta_nlayers)
        self.eta_dropout      = float(args.eta_dropout)
        self.delta            = float(args.delta)
        self.train_embeddings = bool(args.train_embeddings)

        self.theta_act = self._get_activation(getattr(args, "theta_act", "relu"))
        self.t_drop    = nn.Dropout(self.enc_drop)

        # ----- normaliza 'embeddings' si viene como ndarray -----
        if isinstance(embeddings, np.ndarray):
            embeddings = torch.from_numpy(embeddings)

        # ----- matriz de embeddings ρ -----
        # Si entrenamos embeddings: Linear(L->V) con pesos (V,L).
        # Si NO: registramos matriz fija (V,E) como buffer rho_static (con E == rho_size).
        if self.train_embeddings:
            self.rho = nn.Linear(self.rho_size, self.vocab_size, bias=False)
            if isinstance(embeddings, torch.Tensor):
                # esperamos (V,L)
                if embeddings.shape != (self.vocab_size, self.rho_size):
                    raise ValueError(
                        f"Se esperaba embeddings con shape (V,L)=({self.vocab_size},{self.rho_size}), "
                        f"recibido {tuple(embeddings.shape)}"
                    )
                with torch.no_grad():
                    self.rho.weight.copy_(embeddings.to(self.rho.weight.dtype))
        else:
            if embeddings is None:
                raise ValueError("Con train_embeddings=0 debes pasar 'embeddings' (V,E).")
            if not isinstance(embeddings, torch.Tensor):
                raise TypeError("Embeddings debe ser torch.Tensor o np.ndarray.")
            if embeddings.shape[0] != self.vocab_size:
                raise ValueError(
                    f"Embeddings V no coincide con vocab_size: {embeddings.shape[0]} != {self.vocab_size}"
                )
            if embeddings.shape[1] != self.rho_size:
                raise ValueError(
                    f"rho_size ({self.rho_size}) debe coincidir con la dimensión E de embeddings ({embeddings.shape[1]})."
                )
            # buffer fijo (no entrenable)
            self.register_buffer("rho_static", embeddings.detach().clone().float())

        # ----- parámetros variacionales de α (K, T, L) -----
        # Inicialización estable: μ=0, logσ²=0 (σ=1)
        self.mu_q_alpha       = nn.Parameter(torch.zeros(self.num_topics, self.num_times, self.rho_size))
        self.logsigma_q_alpha = nn.Parameter(torch.zeros(self.num_topics, self.num_times, self.rho_size))

        # ----- encoder q(θ|bow, η_t) -----
        self.q_theta = nn.Sequential(
            nn.Linear(self.vocab_size + self.num_topics, self.t_hidden_size),
            self.theta_act,
            nn.Linear(self.t_hidden_size, self.t_hidden_size),
            self.theta_act,
        )
        self.mu_q_theta       = nn.Linear(self.t_hidden_size, self.num_topics, bias=True)
        self.logsigma_q_theta = nn.Linear(self.t_hidden_size, self.num_topics, bias=True)

        # ----- encoder q(η) (LSTM sobre input temporal) -----
        self.q_eta_map = nn.Linear(self.vocab_size, self.eta_hidden_size)
        lstm_drop = self.eta_dropout if self.eta_nlayers > 1 else 0.0
        self.q_eta    = nn.LSTM(self.eta_hidden_size, self.eta_hidden_size,
                                num_layers=self.eta_nlayers, dropout=lstm_drop)
        self.mu_q_eta       = nn.Linear(self.eta_hidden_size + self.num_topics, self.num_topics, bias=True)
        self.logsigma_q_eta = nn.Linear(self.eta_hidden_size + self.num_topics, self.num_topics, bias=True)

    def _get_activation(self, act: str) -> nn.Module:
        act = (act or "").lower()
        return {
            "tanh": nn.Tanh(),
            "relu": nn.ReLU(),
            "softplus": nn.Softplus(),
            "rrelu": nn.RReLU(),
            "leakyrelu": nn.LeakyReLU(),
            "elu": nn.ELU(),
            "selu": nn.SELU(),
            "glu": nn.GLU(),
        }.get(act, nn.ReLU())

    # ---------- utils ----------
    @staticmethod
    def _get_activation(act: str) -> nn.Module:
        return {
            'tanh': nn.Tanh(),
            'relu': nn.ReLU(),
            'softplus': nn.Softplus(),
            'rrelu': nn.RReLU(),
            'leakyrelu': nn.LeakyReLU(),
            'elu': nn.ELU(),
            'selu': nn.SELU(),
            'glu': nn.GLU(),
        }.get(act, nn.Tanh())

    @staticmethod
    def _reparameterize(mu: torch.Tensor, logvar: torch.Tensor, training: bool) -> torch.Tensor:
        if training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    @staticmethod
    def _kl_gaussians(mu_q: torch.Tensor, logvar_q: torch.Tensor,
                      mu_p: torch.Tensor, logvar_p: torch.Tensor) -> torch.Tensor:
        # clamps para estabilidad
        logvar_q = torch.clamp(logvar_q, -10., 10.)
        logvar_p = torch.clamp(logvar_p, -10., 10.)
        var_q = torch.exp(logvar_q)
        var_p = torch.exp(logvar_p)
        kl = 0.5 * ((var_q / var_p) + ((mu_p - mu_q) ** 2) / var_p - 1.0 + (logvar_p - logvar_q))
        return kl.sum(-1)  # suma en la última dim

    def init_hidden(self, batch_size=1):
        w = next(self.parameters())
        nlayers = self.eta_nlayers
        nhid = self.eta_hidden_size
        return (w.new_zeros(nlayers, batch_size, nhid),
                w.new_zeros(nlayers, batch_size, nhid))

    # ---------- componentes ----------
    def get_alpha(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Devuelve:
          alphas_TKL: (T, K, L)
          kl_alpha: escalar
        """
        device_ = self.mu_q_alpha.device
        alphas = torch.zeros(self.num_times, self.num_topics, self.rho_size, device=device_)
        kls = []

        # t=0 ~ N(0, I)
        mu0 = self.mu_q_alpha[:, 0, :]
        ls0 = torch.clamp(self.logsigma_q_alpha[:, 0, :], -10., 10.)
        alphas[0] = self._reparameterize(mu0, ls0, self.training)
        p_mu0 = torch.zeros_like(mu0)
        p_ls0 = torch.zeros_like(ls0)  # log(1)=0
        kls.append(self._kl_gaussians(mu0, ls0, p_mu0, p_ls0))

        # t>0 ~ N(alpha_{t-1}, δ I)
        for t in range(1, self.num_times):
            mut = self.mu_q_alpha[:, t, :]
            lst = torch.clamp(self.logsigma_q_alpha[:, t, :], -10., 10.)
            alphas[t] = self._reparameterize(mut, lst, self.training)
            p_mu_t = alphas[t - 1]
            p_ls_t = torch.log(self.delta * torch.ones_like(mut))
            kls.append(self._kl_gaussians(mut, lst, p_mu_t, p_ls_t))

        kl_alpha = torch.stack(kls).sum()
        return alphas, kl_alpha

    def get_eta(self, rnn_inp_TV: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        rnn_inp_TV: (T, V)
        Devuelve:
          etas_TK: (T, K)
          kl_eta: escalar
        """
        inp = self.q_eta_map(rnn_inp_TV).unsqueeze(1)  # (T,1,H)
        hidden = self.init_hidden(batch_size=1)
        output, _ = self.q_eta(inp, hidden)            # (T,1,H)
        output = output.squeeze(1)                     # (T,H)

        device_ = output.device
        etas = torch.zeros(self.num_times, self.num_topics, device=device_)
        zero_k = torch.zeros(self.num_topics, device=device_)

        # t=0 ~ N(0, I)
        inp0 = torch.cat([output[0], zero_k], dim=0)
        mu0 = self.mu_q_eta(inp0)
        ls0 = torch.clamp(self.logsigma_q_eta(inp0), -10., 10.)
        etas[0] = self._reparameterize(mu0, ls0, self.training)
        kls = [self._kl_gaussians(mu0, ls0, torch.zeros_like(mu0), torch.zeros_like(ls0))]

        # t>0 ~ N(eta_{t-1}, δ I)
        for t in range(1, self.num_times):
            inpt = torch.cat([output[t], etas[t - 1]], dim=0)
            mut = self.mu_q_eta(inpt)
            lst = torch.clamp(self.logsigma_q_eta(inpt), -10., 10.)
            etas[t] = self._reparameterize(mut, lst, self.training)
            kls.append(self._kl_gaussians(mut, lst, etas[t - 1],
                                          torch.log(self.delta * torch.ones_like(mut))))
        kl_eta = torch.stack(kls).sum()
        return etas, kl_eta

    def get_theta(self, eta_TK: torch.Tensor, bows_BV: torch.Tensor, times_B: torch.Tensor):
        """
        eta_TK:  (T, K)
        bows_BV:(B, V)
        times_B:(B,)
        Devuelve: (theta_BK, kl_theta_B)
        """
        idx = times_B.long()
        eta_td = eta_TK[idx]                              # (B,K)
        inp = torch.cat([bows_BV, eta_td], dim=1)        # (B,V+K)
        qth = self.q_theta(inp)
        if self.enc_drop > 0:
            qth = self.t_drop(qth)
        mu_theta = self.mu_q_theta(qth)                  # (B,K)
        ls_theta = torch.clamp(self.logsigma_q_theta(qth), -10., 10.)
        z = self._reparameterize(mu_theta, ls_theta, self.training)
        theta = F.softmax(z, dim=-1)
        prior_ls = torch.zeros_like(mu_theta)            # log(1)=0, prior N(eta_td, I)
        kl_theta_B = self._kl_gaussians(mu_theta, ls_theta, eta_td, prior_ls)  # (B,)
        return theta, kl_theta_B

    
    def get_beta(self, alpha_KTL: torch.Tensor) -> torch.Tensor:
        """
        alpha_KTL: (K, T, L)  →  devuelve β: (K, T, V)
        Aplica temperature scaling: softmax((logits)/tau) a lo largo del eje vocab (última dim).
        """
        K, T, L = alpha_KTL.size()
        flat = alpha_KTL.reshape(K * T, L)  # (K*T, L)

        # logits: (K*T, V)
        if getattr(self, "train_embeddings", False):
            logits = self.rho(flat)                       # capa Linear: emb_dim→V
        else:
            logits = flat @ self.rho_static.t()           # matriz fija: emb_dim×V

        logits = logits.view(K, T, self.vocab_size)       # (K, T, V)

        # --- temperatura ---
        tau = getattr(self, "tau", 1.0)                   # por defecto 1.0 (sin efecto)
        if not torch.is_tensor(tau):
            tau = torch.tensor(tau, dtype=logits.dtype, device=logits.device)
        tau = torch.clamp(tau, min=1e-3)                  # evita división por 0

        # escalar logits por τ y estabilizar (resta del máximo por fila)
        logits = (logits / tau)
        logits = logits - logits.amax(dim=-1, keepdim=True)

        # softmax sobre vocabulario (última dimensión)
        beta = F.softmax(logits, dim=-1)                  # (K, T, V), cada fila suma 1

        return beta

    # ---------- forward ----------
    def forward(self,
                bows_BV: torch.Tensor,
                normalized_bows_BV: torch.Tensor,
                times_B: torch.Tensor,
                rnn_inp_TV: torch.Tensor,
                num_docs_total: int,
                kl_weight: float = 1.0):
        """
        Devuelve:
          loss, nll_mean, kl_alpha_scaled, kl_eta_scaled, kl_theta_mean
        """
        # α (T,K,L) y KL global
        alphas_TKL, kl_alpha = self.get_alpha()

        # η (T,K) y KL global
        etas_TK, kl_eta = self.get_eta(rnn_inp_TV)

        # β (K,T,V) → (T,K,V)
        beta_KTV = self.get_beta(alphas_TKL.permute(1, 0, 2))
        beta_TKV = beta_KTV.permute(1, 0, 2)

        # θ (B,K) y KL por doc
        theta_BK, kl_theta_B = self.get_theta(etas_TK, normalized_bows_BV, times_B)

        # β por doc → (B,K,V)
        beta_b_KV = beta_TKV[times_B.long()]

        # p(w|doc) = θ·β  (B,V) con suavizado ε
        probs_BV = torch.bmm(theta_BK.unsqueeze(1), beta_b_KV).squeeze(1)
        eps = 1e-8
        probs_BV = probs_BV * (1.0 - eps) + eps / probs_BV.size(1)
        log_probs_BV = torch.log(probs_BV.clamp_min(1e-30))

        # NLL media por doc (normalizada por longitud del doc)
        nll_B = -(log_probs_BV * bows_BV).sum(1)                      # (B,)
        lens = bows_BV.sum(1).clamp_min(1.0)
        nll_mean = (nll_B / lens).mean()

        # KL medias
        kl_theta_mean = kl_theta_B.mean()

        # Escala para KL globales (alpha/eta) a nivel "por doc"
        scale = 1.0 / max(int(num_docs_total), 1)

        # Warm-up del KL
        loss = nll_mean + kl_weight * (kl_theta_mean + scale * (kl_alpha + kl_eta))

        # Devolver métricas amigables para logs
        return (loss,
                nll_mean.detach(),
                (scale * kl_alpha).detach(),
                (scale * kl_eta).detach(),
                kl_theta_mean.detach())
