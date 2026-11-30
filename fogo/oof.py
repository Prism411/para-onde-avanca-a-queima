"""Previsões fora da dobra (OOF) do LightGBM com features feitas à mão, para o híbrido árvore → GNN.
Treino: GroupKFold(5) por linhagem final (cada linha de treino recebe a previsão de um modelo que não a viu).
Demais linhas (validação, teste, prospectivo, embargo): modelo treinado no treino inteiro.
Saída: resultados/oof/A.npy (logit por linha) e B.npy (log-prob dos 8 setores, linhas com toque; resto 0)."""
import lightgbm as lgb
import numpy as np
from sklearn.model_selection import GroupKFold

from fogo.dados import RAIZ, carregar, feats_feitas_a_mao

PARAMS = dict(learning_rate=0.05, num_leaves=63, min_child_samples=100, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, verbose=-1, random_state=0, n_jobs=12)


def main():
    out = RAIZ / "resultados" / "oof"
    out.mkdir(parents=True, exist_ok=True)
    d = carregar("estrito")
    H = feats_feitas_a_mao(d).to_numpy()
    P = d.painel.to_numpy(np.float32)
    N = len(P)
    # A
    X = np.c_[P, H]
    y = d.y["toque24"]
    tr = d.treino_ok
    logit = np.zeros(N, np.float32)
    it = 368  # melhor iteração do lgbm_estrito_maos (val 2024) com lr 0.03 -> ~220 com lr 0.05
    for a, b in GroupKFold(5).split(np.flatnonzero(tr), groups=d.grupo[tr]):
        ia, ib = np.flatnonzero(tr)[a], np.flatnonzero(tr)[b]
        m = lgb.LGBMClassifier(**PARAMS, n_estimators=220).fit(X[ia], y[ia])
        logit[ib] = m.predict(X[ib], raw_score=True)
    m = lgb.LGBMClassifier(**PARAMS, n_estimators=220).fit(X[tr], y[tr])
    logit[~tr] = m.predict(X[~tr], raw_score=True)
    np.save(out / "A.npy", logit)
    print("A ok", it)
    # B (8 setores)
    XS = np.c_[P, d.setor.reshape(N, -1), H]
    s8 = d.y["setor8"]
    dirok = ~np.isnan(s8) & (s8 < 8)
    toque = d.y["toque24"] == 1
    trb = tr & dirok
    lp = np.zeros((N, 8), np.float32)
    pb = dict(PARAMS, num_leaves=31)
    alvo_linhas = np.flatnonzero(tr & toque)
    for a, b in GroupKFold(5).split(alvo_linhas, groups=d.grupo[alvo_linhas]):
        ia = alvo_linhas[a]
        ia = ia[dirok[ia]]
        ib = alvo_linhas[b]
        m = lgb.LGBMClassifier(**pb, objective="multiclass", n_estimators=90).fit(XS[ia], s8[ia].astype(int))
        lp[ib] = np.log(np.clip(m.predict_proba(XS[ib]), 1e-6, None))
    m = lgb.LGBMClassifier(**pb, objective="multiclass", n_estimators=90).fit(XS[trb], s8[trb].astype(int))
    resto = np.flatnonzero(toque & ~tr)
    lp[resto] = np.log(np.clip(m.predict_proba(XS[resto]), 1e-6, None))
    np.save(out / "B.npy", lp)
    print("B ok")


if __name__ == "__main__":
    main()
